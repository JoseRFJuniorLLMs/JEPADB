Para sair do nível conceitual e entrar em **especificação de engenharia**, o desenho abaixo detalha matemática de capacidade, layout binário em disco, algoritmos em tempo real (*streaming*), plano físico de execução de consultas e modos de falha de um **Latent World Store (LWS)** nativo para JEPA.

---

## 1. Dimensionamento real: por que o desenho é ditado por I/O

Considere uma carga realista de um V-JEPA / *world model* operando em vídeo ou robótica:

* **Grade espacial:** $N_p = 256$ *patches* por passo temporal ($16 \times 16$)
* **Dimensão latente:** $d = 1024$ em `BF16` ($2\text{ bytes/dim}$)
* **Tamanho bruto de 1 *patch*:** $2048\text{ bytes}$ ($2\text{ KB}$)
* **Tamanho bruto de 1 passo temporal (*frame* latente):** $256 \times 2\text{ KB} = 512\text{ KB}$
* **Taxa de captura:** $10\text{ Hz}$ (10 estados latentes/s) $\implies 5{,}12\text{ MB/s}$ por fluxo

Com **1.000 agentes/câmeras simultâneos**:

* **Ingestão bruta:** $5{,}12\text{ GB/s}$ ($\approx 442\text{ TB/dia}$).
* **Índice HNSW ingênuo em RAM:** se cada *patch* virar um nó de grafo ($M = 32$, 4 bytes por aresta + vetor `BF16`), 1 hora de 1.000 fluxos gera $9{,}2 \times 10^9$ *patches* — **mais de 20 TB de RAM**.

**Conclusão arquitetural:** um banco para JEPA **jamais indexa *patches* individuais no grafo vetorial global**. A indexação vetorial opera sobre **resumos de estado (*scene/slot embeddings*)** ou **âncoras temporais**, enquanto os *patches* ficam em armazenamento colunar comprimido por resíduo e endereçados por coordenada espaço-temporal $(x, y, t)$.

---

## 2. Catálogo Relacional + Layout Físico em Disco

A separação limpa coloca metadados transacionais no **PostgreSQL** e tensores imutáveis em **shards colunares (Lance/Arrow)** escritos em *append-only*.

### 2.1 Catálogo de épocas, trajetórias e saúde de shards (PostgreSQL)

```sql
CREATE TABLE space_epochs (
    epoch_id          BIGSERIAL PRIMARY KEY,
    encoder_hash      TEXT NOT NULL UNIQUE,      -- SHA256 do checkpoint f_theta
    ema_encoder_hash  TEXT NOT NULL,             -- SHA256 de f_theta_bar
    predictor_hash    TEXT NOT NULL,             -- SHA256 de g_phi
    latent_dim        INT  NOT NULL,
    patch_grid        INT[] NOT NULL,            -- ex: '{16,16}'
    metric            TEXT NOT NULL DEFAULT 'cosine',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE epoch_adapters (
    src_epoch_id      BIGINT REFERENCES space_epochs(epoch_id),
    dst_epoch_id      BIGINT REFERENCES space_epochs(epoch_id),
    adapter_uri       TEXT NOT NULL,             -- matriz W (d x d ou low-rank U*V)
    anchor_cosine_p50 REAL NOT NULL,             -- fidelidade mediana no conjunto âncora
    anchor_cosine_p05 REAL NOT NULL,             -- pior 5% (gatilho de re-encodificação)
    PRIMARY KEY (src_epoch_id, dst_epoch_id)
);

CREATE TABLE shards (
    shard_id          UUID PRIMARY KEY,
    epoch_id          BIGINT NOT NULL REFERENCES space_epochs(epoch_id),
    uri               TEXT NOT NULL,             -- s3://... ou nvme://...
    tier              SMALLINT NOT NULL,         -- 0=HOT, 1=WARM, 2=COLD
    min_ts            BIGINT NOT NULL,
    max_ts            BIGINT NOT NULL,
    num_steps         INT NOT NULL,
    mean_surprise     REAL NOT NULL,             -- E[||r||_2]
    p95_surprise      REAL NOT NULL,
    min_dim_std       REAL NOT NULL,             -- métrica anti-colapso
    offdiag_cov_norm  REAL NOT NULL,             -- métrica de redundância (VICReg)
    status            TEXT NOT NULL CHECK (status IN ('active', 'quarantined', 'archived'))
);

CREATE TABLE trajectories (
    trajectory_id     BIGSERIAL PRIMARY KEY,
    epoch_id          BIGINT NOT NULL REFERENCES space_epochs(epoch_id),
    shard_id          UUID NOT NULL REFERENCES shards(shard_id),
    source_id         TEXT NOT NULL,
    step_start        INT NOT NULL,
    step_count        INT NOT NULL,
    total_surprise    REAL NOT NULL
);

```

### 2.2 Layout de registro de um passo temporal (Rust / Arrow)

Em vez de 1 linha por *patch*, o shard armazena **1 linha por passo temporal `(trajectory_id, t)`** com vetores empacotados em *blobs* alinhados a 64 bytes (para leitura SIMD/AVX-512 e *zero-copy* para GPU):

```rust
#[repr(C, align(64))]
pub struct LatentStepHeader {
    pub trajectory_id: u64,
    pub t: u32,
    pub epoch_id: u32,
    pub keyframe_t: u32,         // t do último keyframe completo (âncora)
    pub flags: u16,              // bit0: is_keyframe, bit1: has_action, bit2: ood_alert
    pub num_patches: u16,        // ex: 256
    pub surprise_l2: f32,        // ||r_t||_2 agregado do frame
    pub epistemic_var: f32,      // variância estimada (ensemble/dropout do preditor)
    pub scene_summary_offset: u32, // vetor pooling 1x1024 usado no DiskANN
}

```

Dentro do shard Arrow/Lance, cada passo carrega:

* `scene_vec`: `FixedSizeList<Float16>[1024]` (vetor global do frame para busca aproximada).
* `action_vec`: `FixedSizeList<Float32>[A]` (ação aplicada entre $t-1 \to t$).
* `tier_bitmap`: `FixedSizeBinary[64]` (2 bits por *patch* para 256 *patches*, indicando o nível de precisão daquele *patch*).
* `patches_bf16`: `Binary` (apenas os *patches* de alta surpresa ou *keyframes*).
* `patches_sq4`: `Binary` (apenas os *patches* de média surpresa em 4 bits + `scale`/`zero_point`).
* `mask_bitmap`: `FixedSizeBinary[32]` (máscara original de contexto vs. alvo).

---

## 3. Compressão Orientada a Modelo (Codec Latente tipo H.264)

O preditor $g_\phi$ funciona como um **estimador de movimento no espaço latente**. O banco implementa um codec com **Keyframes (I-frames)** a cada $K$ passos (ex.: $K = 16$) e **Delta-frames (P-frames)** nos passos intermediários.

### 3.1 Quantização assimétrica em 3 níveis por *patch*

Para cada *patch* $i \in \{1, \dots, N_p\}$ no passo $t$, calcula-se o erro relativo do preditor:


$$\delta_{t,i} = \frac{\Vert{}z^{\text{target}}_{t,i} - \hat{z}_{t,i}\Vert{}_2}{\Vert{}z^{\text{target}}_{t,i}\Vert{}_2 + \eta}$$

Cada *patch* recebe um código de 2 bits em `tier_bitmap`:

| Código | Condição | Armazenamento | Custo por *patch* ($d=1024$) |
| --- | --- | --- | --- |
| `00` | $\delta_{t,i} \le \epsilon_{\text{low}}$ (estático / previsto) | **Elidido** — reconstruído por $\hat{z}_{t,i}$ ou cópia do passo $t-1$ | $0\text{ bytes}$ |
| `01` | $\epsilon_{\text{low}} < \delta_{t,i} \le \epsilon_{\text{high}}$ | **Resíduo $r_{t,i}$ em 4-bit SQ** (com escala por bloco de 64 dims) | $\approx 544\text{ bytes}$ |
| `10` | $\delta_{t,i} > \epsilon_{\text{high}}$ (alta surpresa / OOD) | **Estado absoluto $z^{\text{target}}_{t,i}$ em `BF16`** | $2048\text{ bytes}$ |
| `11` | *Patch* mascarado/ausente | Não armazenado | $0\text{ bytes}$ |

### 3.2 Impacto prático e controle de acúmulo de erro (*drift*)

Numa cena típica (50% elididos, 30% em 4-bit SQ, 20% em `BF16`, $K=16$):

* Custo médio por passo cai de **$512\text{ KB}$ para $\approx 175\text{ KB}$** ($\approx 3\times$ menor) com **perda zero** nos 20% de *patches* onde ocorreu dinâmica inesperada.
* **Regra contra erro acumulado:** na reconstrução sequencial de um *rollout*, erros de quantização de `01` se somam. O banco impõe dois limites rígidos:
1. **Teto de horizonte $K$:** força um *keyframe* completo a cada $K$ passos.
2. **Keyframe adaptativo (*Scene Cut*):** se mais de 45% dos *patches* caírem no nível `10`, o passo é automaticamente promovido a *keyframe*, evitando que o preditor degrade o próximo bloco.



---

## 4. Collapse Watchdog em Tempo Real ($O(d)$ por vetor)

Em arquiteturas JEPA, uma atualização ruim do EMA ou da taxa de aprendizado pode colapsar o espaço latente (colapso total para um ponto ou **colapso dimensional**, onde 1024 dimensões viram efetivamente um subespaço de posto 12). Se esses vetores entram no *replay buffer*, o treino se autoenvenena.

Calcular a matriz de covariância exata $C \in \mathbb{R}^{d \times d}$ a cada vetor custa $O(d^2)$ ($\sim 10^6$ ops por *patch*), o que trava a ingestão. O **Watchdog** resolve isso em dois níveis:

1. **Variância marginal via Welford vetorizado ($O(d)$ por *patch*):**
Mantém média $\mu \in \mathbb{R}^d$ e soma de quadrados $M_2 \in \mathbb{R}^d$ por *shard*. No fechamento do *shard*, calcula:

$$\sigma_{\min} = \min_{j} \sqrt{\frac{M_{2,j}}{n - 1} + \varepsilon}, \qquad \bar{\sigma} = \frac{1}{d}\sum_{j=1}^d \sigma_j$$



Se o percentil 5 de $\sigma_j$ cair abaixo do piso $\gamma$ (ex.: $0{,}25$ após LayerNorm), o *shard* vai para `quarantined`.
2. **Redundância dimensional por projeção aleatória (*Sketching* em $O(d \cdot r)$):**
Em vez de manter $C_{d \times d}$ completa, o ingestor mantém um esboço de posto reduzido $S \in \mathbb{R}^{r \times d}$ (com $r = 32$) via matriz Rademacher fixa ou amostragem de $m = 512$ pares de dimensões $(j, k)$:

$$\hat{\rho}_{\text{off}} = \frac{1}{m}\sum_{(j,k) \in \mathcal{P}} \text{Corr}(z_j, z_k)^2$$



Se $\hat{\rho}_{\text{off}}$ subir abruptamente acima da linha de base da época, detecta-se colapso dimensional em **menos de 2% de sobrecarga de CPU**.

---

## 5. Governança de `space_epoch` e Alinhamento Entre Épocas

Quando o *encoder* avança de $E_1 \to E_2$, re-encodar petabytes de histórico é inviável. O banco trata a migração como um problema de **alinhamento geométrico controlado**:

1. **Conjunto Âncora Fixo ($\mathcal{A}$):** o banco reserva 10.000 a 50.000 frames representativos (cobertura estratificada do domínio) armazenados em forma bruta ou comprimida.
2. **Ajuste do Adaptador $W_{1 \to 2}$:** ao registrar a nova época $E_2$, um *worker* calcula $Z_1 = f_{E_1}(\mathcal{A})$ e $Z_2 = f_{E_2}(\mathcal{A})$ e resolve o problema de **Procrustes Ortogonal** (se o espaço é normalizado na hiperesfera) ou **Regressão Ridge de posto baixo**:

$$W_{1 \to 2} = \arg\min_{W^\top W = I} \Vert{}Z_1 W - Z_2\Vert{}_F^2$$



Via SVD de $Z_1^\top Z_2 = U \Sigma V^\top$, a solução fechada é $W_{1 \to 2} = U V^\top$, preservando normas e distâncias cosseno.
3. **Execução de consultas *cross-epoch*:** uma consulta feita em $E_2$ procurando estados antigos em $E_1$ projeta apenas o **vetor de consulta** para trás usando $W_{1 \to 2}^\top$ (custo de 1 multiplicação matriz-vetor), sem tocar no índice histórico.
4. **Gatilho de re-encodificação real:** mede-se o percentil 5 da similaridade cosseno após alinhamento (`anchor_cosine_p05`).
* $\text{p05} \ge 0{,}92$: adaptador linear suficiente.
* $0{,}80 \le \text{p05} < 0{,}92$: substitui $W$ por MLP residual de 2 camadas.
* $\text{p05} < 0{,}80$: o *representation drift* rompeu a equivalência topológica — o banco agenda *background re-encoding* apenas das trajetórias de alta surpresa e arquiva o restante.



---

## 6. Motor de Consulta Híbrido e Planos de Execução

O motor acopla **3 estruturas por `space_epoch`**:

* **DiskANN (Vamana em NVMe)** sobre `scene_vec` (1 vetor por passo, não por *patch*).
* **Índice Morton (Z-order) em $(x, y, t)$** dentro de cada *shard* para recortar sub-regiões espaço-temporais sem ler o frame inteiro.
* **Grafo de Transições em CSR (*Compressed Sparse Row*)** com arestas `(step_u -> step_v, action_id, delta_t, surprise_l2, epistemic_var)`.

### Dois planos físicos críticos que um banco vetorial comum não executa

#### A. Recuperação de *Rollouts* para Planejamento (MPC)

*Consulta lógica:* *"Dado o estado atual $z_q$ e a ação planejada $a_q$, retorne os 32 rollouts reais de horizonte $H=16$ que partiram de estados parecidos sob ações compatíveis e com baixo erro do preditor."*

1. **Estágio 1 (DiskANN em `epoch_id` atual + adaptador se necessário):** busca Top-$256$ candidatos `step_id` próximos a $z_q$ ($< 2\text{ ms}$ em NVMe).
2. **Estágio 2 (Filtro no Grafo CSR):** para cada candidato, inspeciona a aresta de saída sem ler os *patches* do disco; filtra por $\text{sim}(a_{\text{out}}, a_q) > \tau$ e `status == 'active'`.
3. **Estágio 3 (Expansão multi-hop no CSR):** caminha $H=16$ passos à frente coletando a lista de `(shard_id, row_offset)`.
4. **Estágio 4 (Leitura sequencial coalescida):** ordena os acessos por `(shard_id, row_offset)` e faz leitura em lote via `io_uring` + decodificação dos resíduos em paralelo na GPU.

#### B. Mineração de *Hard Negatives* Causais

*Consulta lógica:* *"Encontre pares $(z_a, z_b)$ muito próximos no espaço latente ($\text{cos}(z_a, z_b) > 0{,}95$) que receberam ações quase idênticas, mas divergiram fortemente em $t+k$ ($\text{cos}(z_{a+k}, z_{b+k}) < 0{,}60$)."*

1. Varre os nós de maior `surprise_l2` no índice CSR (onde o preditor já falhou).
2. Para cada nó $u$, consulta vizinhos $v$ no DiskANN dentro do raio $0{,}95$.
3. Compara $z_{u+k}$ vs. $z_{v+k}$ direto via ponteiro do grafo CSR.
4. Entrega esses pares ao *trainer* — esse é exatamente o tipo de dado que força o JEPA a aprender variáveis latentes escondidas (ex.: massa de um objeto, atrito do piso, intenção de outro agente).

---

## 7. Integração com o Treino (Active Replay sem Viés) e Modos de Falha

### 7.1 Amostragem por surpresa sem esquecimento catastrófico

Treinar apenas nos maiores $\Vert{}r_{t+k}\Vert{}$ causa **instabilidade** (o modelo persegue ruído estocástico irredutível, como folhas balançando no vento) e **esquecimento catastrófico** do restante do mundo.

O *Replay Sampler* em Rust resolve isso com duas regras matemáticas:

1. **Separação entre erro aleatório e epistêmico:** a prioridade de um passo $i$ combina surpresa com **ganho de aprendizado** (*learnability* — redução de erro entre duas avaliações do preditor) ou variância epistêmica $\sigma_{\text{ep}}^2$:

$$p_i \propto \left(\alpha \, \Vert{}r_i\Vert{}_2 + \beta \, \sigma_{\text{ep},i} + \varepsilon\right)^\omega$$



Se um passo tem $\Vert{}r_i\Vert{}$ sempre alto mas $\sigma_{\text{ep},i} \approx 0$ (ruído puro imprevisível), ele não domina a fila.
2. **Amostragem estratificada + *Importance Sampling*:** cada *batch* enviado via **Apache Arrow Flight** mistura 50% de passos de alta prioridade, 30% de amostragem uniforme recente e 20% de âncoras históricas, anexando o peso de correção de viés $w_i = (N \cdot p_i)^{-\beta_{\text{IS}}}$ no tensor do *batch*.

### 7.2 Modos de falha que quebram o sistema em produção

| Modo de falha | Sintoma | Mitigação no motor do banco |
| --- | --- | --- |
| **Armadilha da TV ruidosa (*Noisy-TV*)** | Estática ou ruído aleatório gera $\Vert{}r\Vert{}$ infinito e lota a camada quente | Prioridade ponderada por incerteza epistêmica/learnability + teto de cota por `source_id` |
| **Contaminação de épocas** | Busca mistura vetores de $E_1$ e $E_2$, degradando *recall* silenciosamente | Particionamento físico obrigatório por `epoch_id` + checagem de tipo na assinatura RPC |
| **Bloqueio de ingestão pelo preditor** | GPU ocupada trava a escrita de novas trajetórias | Escrita desacoplada: WAL recebe $z_t$ síncrono; *workers* calculam $\hat{z}$, $r$ e compactam em assíncrono |
| **Explosão de *small files*** | Milhares de trajetórias curtas fragmentam o *Object Store* | Compactor em background funde *shards* por `epoch_id` em blocos de $256\text{ MB} - 1\text{ GB}$ |

---

## 8. Ordem realista de construção (MVP em 4 entregas)

1. **Entrega 1 (Armazenamento + Catálogo):** PostgreSQL + *writer* em Rust gravando *shards* Lance/Arrow com `LatentStepHeader` + *Collapse Watchdog* (Welford).
2. **Entrega 2 (Codec de Resíduo):** compressão em 3 níveis (`00`/`01`/`10`) + *keyframes* adaptativos + *benchmark* de erro de reconstrução vs. taxa de compressão.
3. **Entrega 3 (Grafo CSR + Replay Sampler):** servidor Arrow Flight entregando *batches* estratificados por prioridade direto para um `IterableDataset` em PyTorch.
4. **Entrega 4 (DiskANN + Adaptadores Procrustes):** busca híbrida de *rollouts* e mineração de *hard negatives* entre `space_epoch`s.