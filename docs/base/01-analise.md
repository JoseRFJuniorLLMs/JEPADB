Projetar um banco de dados nativo para **JEPA** exige resolver um desalinhamento estrutural: bancos vetoriais comuns assumem **pontos estáticos e independentes** em um espaço fixo. Já um sistema JEPA opera sobre **campos espaço-temporais dinâmicos**, com dois encoders assimétricos (contexto e alvo/EMA), previsões condicionadas a ações e espaços latentes que evoluem durante o treino.

Abaixo está a análise técnica profunda dos gargalos, decisões de arquitetura e trade-offs.

---

## 1. Por que bancos vetoriais tradicionais falham no JEPA

| Dimensão | Banco vetorial comum (HNSW/IVF) | Carga real de um JEPA |
| --- | --- | --- |
| **Unidade de dado** | 1 vetor por item/documento | Grade ou tubo de *patches* $(x, y, t, s)$ com máscara |
| **Relação entre vetores** | Similaridade global (cosseno/L2) | Causalidade, adjacência espacial e transição $(z_t, a_t) \to z_{t+1}$ |
| **Estabilidade do espaço** | Embedding fixo após ingestão | *Representation drift* contínuo (pesos mudam a cada época/EMA) |
| **Padrão de leitura** | Top-$k$ pontual de baixa latência | *Batching* sequencial de trajetórias + mineração por erro alto |
| **Valor do dado** | Todos os vetores têm o mesmo peso | Regiões previsíveis são redundantes; alta surpresa vale mais |

Se você jogar *patches* de vídeo de um V-JEPA em um banco vetorial comum, o índice explode em RAM, a busca ignora a geometria da cena e qualquer atualização do *encoder* invalida o índice inteiro.

---

## 2. Modelo formal de estado, transição e resíduo

Em vez de armazenar apenas $z$, o banco precisa separar explicitamente **observação**, **previsão** e **resíduo**:

* **Estado observado (Contexto e Alvo):** $z_t = f_\theta(x_t)$ e $z^{\text{target}}_{t+k} = f_{\bar{\theta}}(x_{t+k})$, onde $\bar{\theta}$ é a média móvel exponencial (EMA) do *encoder*.
* **Estado previsto:** $\hat{z}_{t+k} = g_\phi(z_t, a_{t:t+k-1}, m)$, condicionado à sequência de ações $a$ e à máscara $m$.
* **Resíduo latente (surpresa):**

$$r_{t+k} = z^{\text{target}}_{t+k} - \hat{z}_{t+k}$$



**Por que armazenar $r_{t+k}$ muda o banco inteiro:**

1. **Compressão orientada a modelo:** se o preditor $g_\phi$ já explica 90% da dinâmica de um fundo estático, você não precisa armazenar todos os $z_{t+k}$ em alta precisão — basta guardar o estado-âncora $z_t$, a ação $a_t$ e o resíduo $r_{t+k}$ quantizado (ou descartar se $\Vert{}r_{t+k}\Vert{} < \epsilon$).
2. **Priorização de treino (*Active Replay*):** o *DataLoader* consulta diretamente os segmentos com maior $\Vert{}r_{t+k}\Vert{}$ ou maior incerteza epistêmica, em vez de amostrar uniformemente.
3. **Detecção de anomalia / OOD:** picos persistentes de $\Vert{}r_{t+k}\Vert{}$ em produção sinalizam mudança de domínio sem precisar de rótulo humano.

---

## 3. Layout físico, hierarquia de memória e compressão

O volume de dados de *world models* (ex.: 256–1024 *patches* por frame, dimensão $d = 1024$) inviabiliza manter tudo em RAM. O armazenamento precisa de três camadas:

1. **Camada Quente (RAM / NVMe — *Ring Buffer* + LSM):** recebe trajetórias recém-geradas em *append-only* (formato Arrow/IPC em memória), já calculando estatísticas de variância por dimensão.
2. **Camada Morna (NVMe — *Shards* colunares por `space_epoch`):** arquivos imutáveis (estilo Lance/Parquet) ordenados por `(trajectory_id, t, patch_id)`. Isso permite leitura sequencial com *zero-copy* direto para a GPU via `mmap` ou GPUDirect.
3. **Camada Fria (*Object Store* — *Keyframes* + Resíduos):** mantém apenas estados-âncora em BF16 e deltas/resíduos comprimidos com **quantização assimétrica**:
* *Patches* com $\Vert{}r\Vert{} \le \epsilon$: quantização agressiva (4-bit SQ ou PQ) ou *dedup* por ponteiro para o *patch* anterior.
* *Patches* com $\Vert{}r\Vert{} > \epsilon$: mantidos em FP16/BF16 para não destruir o sinal de erro que alimenta o próximo ciclo de treino.



---

## 4. Motor de índices e consultas especializadas

Um banco para JEPA precisa de **três índices acoplados**, todos particionados por `space_epoch`:

* **Índice Latente (DiskANN / HNSW particionado):** busca aproximada de estados parecidos ($z \approx z_q$), sempre filtrada por `space_epoch` e opcionalmente por `entity_slot`.
* **Índice Espaço-Temporal (R-tree / Z-order curve em $(x, y, t)$):** resolve consultas de vizinhança física e janela temporal sem varrer o índice vetorial inteiro.
* **Grafo de Transições (CSR — *Compressed Sparse Row*):** conecta nós de estado $z_t \xrightarrow{a_t, \, \Vert{}r\Vert{}} z_{t+1}$. É o que viabiliza:
* **Planejamento / MPC:** recuperar *rollouts* reais passados a partir de um estado semelhante ao atual.
* **Mineração de *hard negatives*:** encontrar estados $z'$ próximos no espaço latente, mas que levaram a transições divergentes sob a mesma ação $a_t$.



---

## 5. Governança do espaço latente e modos de falha

Aqui está onde a maioria dos protótipos quebra na prática:

* **Versionamento de época (`space_epoch`) e adaptadores:** nunca misture vetores de checkpoints diferentes no mesmo índice. Quando o *encoder* evolui de $E_1 \to E_2$, o banco cria uma nova partição `space_epoch = 2`. Consultas entre épocas usam um **projetor linear leve** ($W_{1\to 2}$) treinado sobre um pequeno conjunto âncora, evitando re-encodar petabytes imediatamente.
* **Guarda contra colapso de representação (*Collapse Watchdog*):** um risco clássico de arquiteturas JEPA é o colapso (todos os vetores convergindo para uma constante ou subespaço pobre). O banco deve monitorar na ingestão, por *shard*, a **variância por dimensão** e a **covariância fora da diagonal** (métricas estilo VICReg). Se a variância média cair abaixo de um limiar, o *shard* é marcado como `quarantined` e não entra no *replay buffer*.
* **Consistência eventual controlada:** a escrita do estado observado ($z_t$) é síncrona e durável (WAL); o cálculo de predições ($\hat{z}_{t+k}$), resíduos ($r_{t+k}$) e atualização do índice vetorial acontece em *workers* assíncronos, sem travar a taxa de captura.

---

## 6. Arquitetura prática (o que construir vs. o que reusar)

Se a meta for tirar isso do papel sem passar 3 anos reescrevendo um SGBD do zero:

* **Reusar:**
* **Metadados, linhagem, `space_epoch` e catálogo de trajetórias:** PostgreSQL.
* **Armazenamento colunar de tensores e *random access* rápido:** Lance ou Parquet + Apache Arrow Flight (para streaming direto ao PyTorch/JAX).


* **Construir (em Rust):**
* **Ingestor + *Collapse Watchdog*:** valida variância, calcula resíduos e decide compressão assimétrica.
* **Motor de *Rollout* e *Replay Sampler*:** lê o grafo CSR + *shards* colunares e entrega *batches* prontos `(context_patches, actions, target_patches, weights)` priorizados por surpresa.