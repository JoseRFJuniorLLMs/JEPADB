<p align="center">
  <img src="docs/assets/jepadb-logo.png" alt="JEPADB, Joint-Embedding Predictive Database" width="420">
</p>

# JEPADB

**Joint-Embedding Predictive Database:** um banco para estados latentes, transições e memória de modelos de mundo.

> **Estado: em construção.** O código está sendo escrito no ramo [`motor`](https://github.com/JoseRFJuniorLLMs/JEPADB/tree/motor), com testes; aqui no `main` estão as especificações. Ainda não há versão para usar, nem benchmark. Todo número de desempenho é conta, medida de outra peça ou hipótese, e está dito qual.

## O que é

Modelos JEPA aprendem prevendo a **representação** de uma parte do dado, e não os pixels. Um sistema assim produz grades de vetores no tempo, ações, previsões e erros de previsão. Um banco vetorial comum só guarda vetores soltos.

O JEPADB guarda a **trajetória** inteira: estados, ações, resíduos e a versão do modelo que deu sentido aos números. E entrega janelas de treino já amostradas, com o peso que corrige o viés.

- **Serve para** treinar preditores e modelos de mundo com *encoder* congelado, recuperar trechos parecidos e vigiar produção.
- **Não serve para** guardar latentes enquanto o *encoder* ainda está treinando: eles envelhecem a cada passo. Nesse caso o banco só indica que mídia reler.

É um produto próprio, em Rust, com o código escrito do zero, um único ponto de commit e sem PostgreSQL. O desenho aproveita a experiência do [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB).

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

- **Já tem código e testes**, em ramos à parte: o log, as épocas (`space_epoch`) com o ajuste de Procrustes, e o sorteio do Active Replay.
- **Em andamento:** o vigia (Collapse Watchdog) e a busca exata.
- **Previsto:** o codec de 3 níveis, HNSW/DiskANN, CSR, Arrow Flight e os rollouts.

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
| [08](docs/specs/08-durabilidade-e-recuperacao.md) | Durabilidade, catálogo, recuperação | inicial |
| [09](docs/specs/09-api-e-integracao-ml.md) | API, Flight, PyTorch e JAX | inicial |
| [10](docs/specs/10-testes-e-roadmap.md) | Experimento de valor, testes, plano | pronta |
| [11](docs/specs/11-reaproveitamento-heraclitusdb.md) | Reaproveitamento do HeraclitusDB | pronta |
| 12 | Índices vetorial e espaço-temporal | prevista |
| 13 | Rollouts e pares divergentes | prevista |
| 14 | Camadas, compactação, retenção, exclusão | prevista |
| 15 | Segurança, cifra, auditoria, operação | prevista |

Também: [decisões e perguntas em aberto](docs/DECISOES.md), [revisões recebidas](docs/REVISOES.md), [referências](docs/REFERENCIAS.md), [contas e simulações](docs/specs/contas/), [documentos históricos](docs/base/).

## Para quem vai revisar

Aponte pelo ID do requisito, por exemplo `JEPA-0001-R1`, dizendo o que falha e em que situação. O que mais precisa de crítica:

1. **A tese.** Guardar latentes só se paga com *encoder* congelado. Há caso importante fora disso?
2. **Um commit, com tensor fora do log** ([01](docs/specs/01-arquitetura.md), [11](docs/specs/11-reaproveitamento-heraclitusdb.md)). Há uma queda que deixe o catálogo apontando para dado ausente?
3. **As divergências P1 a P8** em [DECISOES](docs/DECISOES.md#divergências-registradas).
4. **A escolha de crates** da [11](docs/specs/11-reaproveitamento-heraclitusdb.md): alguma que deveria ser reescrita, ou o contrário?

## Como contribuir

Abra uma *issue* com o ID do requisito, ou um *pull request* em uma spec por vez. Número novo precisa de fonte ou de conta que se possa rodar. A licença ainda não foi escolhida: ver [D1](docs/DECISOES.md#d1-licença).

```bash
python3 docs/specs/contas/dimensionamento.py   # só Python padrão
python3 docs/specs/contas/simulacoes.py        # precisa de numpy
```
