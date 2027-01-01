# SPEC-006 — Collapse Watchdog e quarentena

## Objetivo
Detectar sinais de colapso total/dimensional e impedir que shards suspeitos alimentem replay padrão. Não certifica qualidade semântica do modelo.

## Métricas por epoch/fonte/shard/janela
Welford para média/variância marginal, percentis de desvio padrão, normas, duplicatas/quase duplicatas, estimativa de posto efetivo, correlação amostrada/sketch de covariância, distribuição de surprise/residual e divergência contexto-alvo.

## Complexidade
Welford marginal é O(d) por vetor, mas não detecta todos os colapsos dimensionais. Sketching tem custo e erro próprios e precisa ser validado com colapsos sintéticos. Não declarar overhead fixo sem benchmark.

## Baselines
Thresholds são versionados por epoch/fonte, com warm-up, amostra mínima e robustez a outliers. Não usar limiar global 0,25 sem considerar escala, normalização e domínio.

Estados: healthy, suspect, quarantined, recovering, retired. Toda transição registra motivo, métricas, janela, algoritmo e ator.

## Política
Suspect sinaliza e pode limitar elegibilidade; quarantined não entra no replay padrão, mas permanece disponível em modo diagnóstico; recovering exige janela validada; healthy é elegível; retired não recebe novas escritas. Nunca apagar dados automaticamente.

Decisão retorna status, score, métricas, baseline, janela, confiança, reason codes e watchdog_version. Override é auditado e não apaga decisão original.

---

# Detalhamento

**Estado:** rascunho; nada implementado.

> **Proposta P7.** A saúde é por **segmento** (trecho de uma trajetória em um shard). Um shard mistura muitas fontes, e uma câmera parada não pode tirar as outras do treino.

## O que cada medida enxerga

Simulação com vetores sintéticos de 1.024 dimensões, 8.192 amostras ([saída](contas/resultado-simulacoes.txt), S3):

| Caso | p5 do desvio | Correlação² média | Posto efetivo | Posto por esboço de 32 |
|---|---|---|---|---|
| Saudável | 0,99 | 0,0001 | 1.008 | 31,9 |
| **Posto 12, girado** | **0,64** | 0,083 | 12,0 | 11,3 |
| Posto 128, girado | 0,91 | 0,007 | 127,9 | **30,9** |
| **Cena parada, *encoder* bom** | **0,05** | 0,0001 | 1.008 | 31,9 |
| Ruído puro, sem informação | 0,99 | 0,0001 | 1.008 | 31,9 |

- **Variância por dimensão** perde o colapso de posto 12 (passa do piso de 0,25) e acusa a cena parada, que é normal.
- **Esboço de posto 32** não distingue 128 de 1.008: ele não consegue ver acima de 32.
- **Correlação de 512 pares** olha 0,1 % dos 523.776 pares. A média sai razoável quando a redundância é espalhada, e varia de 0,0001 a 0,0118 quando 64 dimensões são cópias umas das outras. E muda com a base: a mesma nuvem deu 0,0001 nos eixos e 0,21 girada.
- **Posto efetivo** não muda com a base e separa os casos.
- **Nenhuma** percebe ruído puro. Posto alto é necessário, não suficiente ([RankMe](../REFERENCIAS.md#rankme)). Saúde estatística não é qualidade.

## Duas perguntas separadas

| Pergunta | Onde se mede | Ação |
|---|---|---|
| **O *encoder* colapsou?** | No conjunto fixo de referência da época, ao registrá-la; e na janela global de muitas fontes | Época não vira `active`; alarme |
| **Esta fonte está estranha?** | Janela por fonte, contra a linha de base **dela** | Segmento `suspect` ou `quarantined` |

Assim a câmera parada aparece como fonte sem novidade, e não como colapso.

## Cálculo

Por janela (`watchdog.window_vectors`):

1. **Na ingestão, O(d) por vetor:** Welford para média e variância; norma; contagem de não finitos; fração de *patches* quase iguais aos do passo anterior.
2. **Amostra:** reservatório de vetores sorteados, limitado por passo para não pegar só vizinhos.
3. **No fechamento, em segundo plano:** covariância exata da amostra e autovalores. Com 8.192 amostras são 8,6 bilhões de multiplicações, uma vez por janela.

```text
posto_efetivo = exp( - soma_k p_k ln p_k ),   p_k = s_k / soma s    s_k = raiz dos autovalores da covariância
```

Diferenças para o RankMe, que não devem ser esquecidas: centralizamos os dados, e medimos a saída do *encoder*. Por isso só se compara com a linha de base da mesma época, nunca com números de artigo. Com `n` amostras o posto não passa de `n-1`: a amostra precisa ser bem maior que `d`.

O Welford por vetor é barato, mas não grátis; "menos de 2 % de CPU" não foi medido.

## Estados

```mermaid
stateDiagram-v2
    [*] --> unknown
    unknown --> healthy
    unknown --> suspect
    healthy --> suspect
    suspect --> healthy
    suspect --> quarantined
    healthy --> quarantined
    quarantined --> recovering: revisão ou nova regra
    recovering --> healthy
    recovering --> quarantined
    healthy --> retired
```

Acrescentamos `unknown` aos cinco estados do texto inicial: dado recém-chegado ainda não foi avaliado, e chamá-lo de saudável seria mentira. Por padrão `unknown` **não** entra no replay.

A mudança de estado é um evento novo no log. O dado não é tocado.

## Regras iniciais

| Sinal | `suspect` | `quarantined` |
|---|---|---|
| Não finito | qualquer um | acima de 0,1 % dos vetores |
| Posto efetivo na janela global, em relação à linha de base | abaixo de 0,70 | abaixo de 0,40 em duas janelas seguidas |
| p5 do desvio, em relação à linha de base da fonte | abaixo de 0,50 | sozinho, nunca |
| Norma média, em relação à linha de base | fora de 4 desvios | fora de 8 desvios, em duas janelas |
| Passos quase repetidos | acima de 95 % | nunca: é cena parada, só reduz a prioridade |

Todos são parâmetros (`watchdog.*`), a ajustar com os testes abaixo.

## Requisitos

- **JEPA-0006-R1** O vigia DEVE usar posto efetivo sobre amostra, além da variância por dimensão.
- **JEPA-0006-R2** Variância baixa sozinha NÃO DEVE causar quarentena.
- **JEPA-0006-R3** Época nova DEVE passar pelo conjunto de referência antes de ficar `active`.
- **JEPA-0006-R4** Toda decisão DEVE gravar medidas, linha de base, versão do vigia, janela e motivo.
- **JEPA-0006-R5** Segmento `quarantined` ou `unknown` NÃO DEVE entrar em replay nem em índice padrão, e DEVE poder ser lido em modo diagnóstico.
- **JEPA-0006-R6** O vigia NÃO DEVE atrasar a confirmação da escrita, nem apagar dado.
- **JEPA-0006-R7** Mudança manual DEVE registrar quem e por quê, sem apagar a decisão anterior.
- **JEPA-0006-R8** Com menos de `watchdog.min_samples` (inicial: 4 × d) vetores, o resultado DEVE ser `unknown`.
- **JEPA-0006-R9** Mudança de saúde depois de um sorteio DEVE valer para os próximos lotes; os lotes já entregues DEVEM ser localizáveis.

## Falhas e recuperação

- Vigia parado: a escrita segue, e os segmentos ficam `unknown`. O atraso aparece em métrica.
- Linha de base errada: registra-se outra, e os segmentos são reavaliados. As decisões antigas ficam.

## Critérios de aceitação

- Banco de casos sintéticos: colapso total; postos 4, 12, 64 e 256; base girada; dimensões copiadas; cena parada; ruído; fonte com muitos valores estranhos. Cada um com a resposta esperada escrita antes (cobre JEPA-0006-R1, JEPA-0006-R2 e JEPA-0006-R8).
- *Encoder* com pesos zerados em uma camada não vira época `active` (cobre JEPA-0006-R3).
- Segmento em quarentena não aparece em 10 milhões de sorteios (cobre JEPA-0006-R5).
- Com o vigia travado, a latência de confirmação não muda além do ruído medido (cobre JEPA-0006-R6).
- O histórico de um segmento mostra todas as decisões, e dá a lista de lotes que o usaram (cobre JEPA-0006-R4, JEPA-0006-R7 e JEPA-0006-R9).

## Questões em aberto

- **Q1. Usar o SIGReg do [LeJEPA](../REFERENCIAS.md#lejepa) como sinal?** Ele mede a distância para uma gaussiana isotrópica, e só faz sentido em modelo treinado para isso. Recomendação: opcional por época, depois do MVP.
- **Q2. Vetores do mesmo quadro são parecidos entre si**, e reduzem a amostra efetiva. Recomendação: no máximo 4 *patches* por passo, e medir.
