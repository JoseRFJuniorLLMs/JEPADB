<p align="center">
  <img src="docs/assets/jepadb-logo.png" alt="JEPADB, Joint-Embedding Predictive Database" width="420">
</p>

# JEPADB

**Joint-Embedding Predictive Database:** a memória viva do que um modelo JEPA entendeu, com o tempo, as ações e o que o surpreendeu.

> **Estado: em construção.** O código entra aqui no `main` à medida que compila e passa nos testes. Ainda não há versão para usar, nem benchmark. Todo número de desempenho aqui é conta, medida de outra peça ou hipótese, e está dito qual.

## Em 30 segundos

Um carro filma a rua. O vídeo fica onde sempre ficou, no disco ou na nuvem. Um *encoder* JEPA olha cada instante e devolve uma grade de vetores: o que ele entendeu da cena. É isso que o JEPADB guarda, ligado ao instante, à ação e à versão do modelo.

Um passo, escrito para gente ler (no disco ele é binário):

| Campo | Exemplo | O que é |
|---|---|---|
| `trajectory_id`, `step_index` | 17, 42 | O instante 42 do trajeto 17. O 41 e o 43 são os vizinhos |
| `space_epoch_id` | 3 | A versão exata do *encoder*, conhecida pelo *hash* dos pesos |
| `patches` | 16 × 16 vetores | O que o modelo viu em cada pedaço da imagem |
| `summary` | 1 vetor | A cena inteira, para buscar cenas parecidas |
| `action_in` | volante −0,15; freio 0,40 | A ação que levou a este instante |
| mídia de origem | `cam04.mp4`, 4,2 s | O ponteiro para o vídeo |
| `surprise` | 0,84 | Quanto o preditor errou. Chega depois, como anotação |
| saúde | `healthy` | Se o trecho pode ir para o treino |

Um pedestre entra na faixa, o preditor não esperava, a surpresa sobe. No dia seguinte, quem treina pede ao banco as janelas em que o modelo mais errou, e recebe os passos, as ações e o peso que corrige o viés do sorteio. Sem abrir o vídeo.

## O que é, e o que não é

- **Serve para** treinar preditores e modelos de mundo com *encoder* congelado, gravar ao vivo o que robôs e câmeras veem, achar trechos parecidos e vigiar produção.
- **Não substitui o vídeo.** O pré-treino do *encoder* muda os pesos a cada passo e precisa dos pixels. Aí o JEPADB só indica que trecho reler.
- **Não economiza disco por si.** Sem compressão, 16 × 16 vetores de 1.024 números a 10 passos por segundo são 5,24 MB/s, mais que um vídeo comprimido. Um codec que guarda só o que mudou está previsto, e depende de medir se compensa ([SPEC-004](docs/specs/04-codec-preditivo.md)).
- **Não prova causa.** Guarda o que veio depois do quê.

É um produto próprio, em Rust, com o código escrito do zero, um único ponto de commit e sem PostgreSQL. O desenho aproveita a experiência do [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB) ([o que veio de lá](docs/specs/11-reaproveitamento-heraclitusdb.md)).

## Onde o JEPADB entra

O JEPADB é a memória de um agente que percebe, prevê e age, inspirado na arquitetura de agente autônomo de Yann LeCun ([notas de aula](https://arxiv.org/abs/2306.02572)).

```mermaid
flowchart TB
    CFG["Configurator<br/>(Objetivos e Controle)"]

    PERC["Perception<br/>(Encoder I-JEPA / V-JEPA)<br/>x_t → z_t"]
    WM["World Model<br/>(Preditor g_phi)<br/>(z_t, a_t) → z_hat"]
    COST["Cost / Critic<br/>(Intrinsic Cost + Trainable Critic)"]
    ACTOR["Actor / MPC<br/>(Planejamento de Ações)"]
    ENV(["Ambiente / Mundo Físico"])

    subgraph JEPADB["JEPADB — Memória Episódica (código próprio em Rust)"]
        direction TB
        WD["Collapse Watchdog O(d)<br/>(Welford + Sketching)"]
        CODEC["Codec Preditivo 3 Níveis<br/>(00 Elidido | 01 SQ-4bit | 10 BF16)"]
        RIVER["O Rio — Log Imutável + ULID DAG<br/>(Trajetórias Causais)"]
        IDX["Índices por space_epoch<br/>(HNSW/DiskANN + CSR + Procrustes)"]
        WD --> CODEC --> RIVER --> IDX
    end

    CFG -.-> PERC
    CFG -.-> WM
    CFG -.-> COST

    PERC -->|"z_t (patches)"| WM
    WM -->|"z_hat (estado previsto)"| COST

    PERC -->|"z_t, raw_ref, space_epoch"| WD
    WM -->|"z_hat, resíduo r_t, incerteza"| CODEC
    COST -->|"custo / sinal de surpresa"| RIVER

    IDX -->|"Active Replay (Arrow Flight)"| WM
    IDX -->|"Trajetórias históricas (Critique)"| COST
    IDX -->|"Rollouts MPC (top-k)"| ACTOR
    COST -->|"energia / custo previsto"| ACTOR
    ACTOR -->|"ação executada a_t"| RIVER
    ACTOR -->|"a*"| ENV
```

- **Já tem código e testes**: o log, o vigia (Collapse Watchdog), as épocas (`space_epoch`) com o ajuste de Procrustes, e o sorteio do Active Replay.
- **Em andamento:** a entrada de dados, a busca exata e o servidor.
- **Previsto:** o codec de 3 níveis, HNSW/DiskANN, CSR, Arrow Flight e os rollouts.

O que cada seta leva, e o que fica fora do banco, está na [SPEC-000](docs/specs/00-visao-e-principios.md#onde-o-jepadb-entra-em-um-agente).

## Como está

| Parte | Crate | Situação |
|---|---|---|
| Tipos, erros, disco trocável | `jepa-types` | escrita e testada |
| Log e chaves por trajetória | `jepa-wal` | escrita; testada com queda em cada operação de disco |
| Bytes do bloco e do shard | `jepa-format` | escrita e testada |
| Catálogo: épocas, saúde, adaptadores | `jepa-catalog` | escrito e testado |
| Arquivos de blocos | `jepa-storage` | escrita; testada com queda em cada operação de disco |
| Motor: junta tudo em um só ponto de commit, e confere tudo | `jepa-engine` | escrito; testado com queda em cada operação de disco e com `kill -9` |
| Vigia de colapso | `jepa-ingest` | escrito e testado; a entrada de dados está em andamento |
| Sorteio de janelas de treino (Active Replay) | `jepa-replay` | escrito e testado |
| Busca exata | `jepa-index-vector` | em andamento |
| Servidor e cliente Python | `jepa-server` | em andamento |
| Máquina simulada, que falha de propósito | `jepa-testkit` | escrita, e usada pelos testes das outras |
| Codec, índice aproximado, *rollouts* | — | esperam o [experimento de valor](docs/specs/10-testes-e-roadmap.md#experimento-de-valor-a-pergunta-que-decide-o-projeto) |

```bash
cargo test --workspace            # testes, com a máquina simulada que falha de propósito
python3 -I scripts/regras.py      # dependências, licenças e requisitos sem teste
```

## Especificações

**Pronta** quer dizer aberta a crítica, e não aprovada. **Inicial** tem só o texto de partida, sem requisitos numerados.

| Spec | Assunto | Situação |
|---|---|---|
| [00](docs/specs/00-visao-e-principios.md) | Visão, escopo, glossário | pronta |
| [01](docs/specs/01-arquitetura.md) | Arquitetura e ordem de escrita | pronta |
| [02](docs/specs/02-workspace-e-crates.md) | Crates e dependências | pronta |
| [03](docs/specs/03-modelo-de-dados-e-formato.md) | Modelo de dados e formato | pronta |
| [04](docs/specs/04-codec-preditivo.md) | Codec e keyframes | pronta |
| [05](docs/specs/05-space-epoch.md) | Épocas e adaptadores | pronta |
| [06](docs/specs/06-collapse-watchdog.md) | Vigia de colapso | pronta |
| [07](docs/specs/07-active-replay-e-consultas.md) | Replay, transições e consultas | inicial |
| [08](docs/specs/08-durabilidade-e-recuperacao.md) | Durabilidade, catálogo, recuperação | pronta |
| [09](docs/specs/09-api-e-integracao-ml.md) | API, Flight, PyTorch e JAX | inicial |
| [10](docs/specs/10-testes-e-roadmap.md) | Experimento de valor, testes, plano | pronta |
| [11](docs/specs/11-reaproveitamento-heraclitusdb.md) | O que vem do HeraclitusDB | pronta |
| 12 | Índices vetorial e espaço-temporal | prevista |
| 13 | Rollouts e pares divergentes | prevista |
| 14 | Camadas, compactação, retenção, exclusão | prevista |
| 15 | Segurança, cifra, auditoria, operação | prevista |

Também: [decisões e perguntas em aberto](docs/DECISOES.md), [revisões recebidas](docs/REVISOES.md), [referências](docs/REFERENCIAS.md), [contas e simulações](docs/specs/contas/), [documentos históricos](docs/base/).

## Para quem vai revisar

Aponte pelo ID do requisito, por exemplo `JEPA-0001-R1`, dizendo o que falha e em que situação. O que mais precisa de crítica:

1. **A tese.** Guardar latentes só se paga com *encoder* congelado. Há caso importante fora disso?
2. **Um commit, com tensor fora do log** ([01](docs/specs/01-arquitetura.md), [11](docs/specs/11-reaproveitamento-heraclitusdb.md)). Há uma queda que deixe o catálogo apontando para dado ausente?
3. **As divergências P1 a P10** em [DECISOES](docs/DECISOES.md#divergências-registradas).
4. **Cortar ou recusar** uma cauda ilegível ([08](docs/specs/08-durabilidade-e-recuperacao.md#cauda-ilegível-cortar-ou-recusar)): há um caso em que a regra erra?

## Como contribuir

Abra uma *issue* com o ID do requisito, ou um *pull request* em uma spec por vez. Número novo precisa de fonte ou de conta que se possa rodar. A licença ainda não foi escolhida: ver [D1](docs/DECISOES.md#d1-licença).

```bash
python3 docs/specs/contas/dimensionamento.py   # só Python padrão
python3 docs/specs/contas/simulacoes.py        # precisa de numpy
```
