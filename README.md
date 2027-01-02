<p align="center">
  <img src="docs/assets/jepadb-logo.png" alt="JEPADB, Joint-Embedding Predictive Database" width="420">
</p>

# JEPADB

**Joint-Embedding Predictive Database:** the living memory of what a JEPA model understood, with the time, the actions and what surprised it.

> **Status: under construction.** Code lands here on `main` as soon as it compiles and passes the tests. There is no usable release yet. What has been measured comes from small virtual machines, and each result links to its command and its limits. Any other performance figure here is a calculation or a hypothesis, and the text says which.

The specifications, the decision log and the code comments are written in Portuguese; this README is in English.

## In 30 seconds

A car films the street. The video stays where it always was, on disk or in the cloud. A JEPA encoder looks at each instant and returns a grid of vectors: what it understood of the scene. That is what JEPADB stores, tied to the instant, the action and the model version.

One step, written for people to read (on disk it is binary):

| Field | Example | What it is |
|---|---|---|
| `trajectory_id`, `step_index` | 17, 42 | Instant 42 of trajectory 17. Instants 41 and 43 are its neighbors |
| `space_epoch_id` | 3 | The exact version of the encoder, known by the hash of its weights |
| `patches` | 16 × 16 vectors | What the model saw in each piece of the image |
| `summary` | 1 vector | The whole scene, for finding similar scenes |
| `action_in` | steering −0.15; brake 0.40 | The action that led to this instant |
| source media | `cam04.mp4`, 4.2 s | The pointer to the video |
| `surprise` | 0.84 | How wrong the predictor was. It arrives later, as an annotation |
| health | `healthy` | Whether the segment may be used for training |

A pedestrian steps into the lane, the predictor did not expect it, and the surprise goes up. The next day, whoever trains the model asks the database for the windows where it was most wrong, and gets the steps, the actions and the weight that corrects the sampling bias. Without opening the video.

## What it is, and what it is not

- **It is for** training predictors and world models on top of a frozen encoder, recording live what robots and cameras see, finding similar segments and monitoring production.
- **It does not replace the video.** Pre-training the encoder changes the weights at every step and needs the pixels. There, JEPADB only tells you which segment to read again.
- **It does not save disk space by itself.** Uncompressed, 16 × 16 vectors of 1,024 numbers at 10 steps per second are 5.24 MB/s, more than a compressed video. A codec that stores only what changed is planned, and depends on measuring whether it pays off ([SPEC-004](docs/specs/04-codec-preditivo.md)).
- **It is not faster than files.** For a finished dataset that nobody is still writing, memory-mapped `.npy` read six times faster in [our comparison](experimentos/arquivos/RESULTADO.md). JEPADB has to pay for itself with what files do not do: recording while someone trains, surviving a crash, erasing, searching, and knowing which model made each vector.
- **It does not prove causation.** It stores what came after what.

It is a product of its own, in Rust, with code written from scratch, a single commit point and no PostgreSQL. The design builds on the experience of [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB) ([what came from there](docs/specs/11-reaproveitamento-heraclitusdb.md)).

## Where JEPADB fits

JEPADB is the memory of an agent that perceives, predicts and acts, inspired by Yann LeCun's autonomous agent architecture ([lecture notes](https://arxiv.org/abs/2306.02572)).

```mermaid
flowchart TB
    CFG["Configurator<br/>(Goals and Control)"]

    PERC["Perception<br/>(I-JEPA / V-JEPA Encoder)<br/>x_t → z_t"]
    WM["World Model<br/>(Predictor g_phi)<br/>(z_t, a_t) → z_hat"]
    COST["Cost / Critic<br/>(Intrinsic Cost + Trainable Critic)"]
    ACTOR["Actor / MPC<br/>(Action Planning)"]
    ENV(["Environment / Physical World"])

    subgraph JEPADB["JEPADB — Episodic Memory (its own code, in Rust)"]
        direction TB
        WD["Collapse Watchdog O(d)<br/>(Welford + Sketching)"]
        CODEC["3-Level Predictive Codec<br/>(00 Elided | 01 SQ-4bit | 10 BF16)"]
        RIVER["The River — Immutable Log + ULID DAG<br/>(Causal Trajectories)"]
        IDX["Indexes per space_epoch<br/>(HNSW/DiskANN + CSR + Procrustes)"]
        WD --> CODEC --> RIVER --> IDX
    end

    CFG -.-> PERC
    CFG -.-> WM
    CFG -.-> COST

    PERC -->|"z_t (patches)"| WM
    WM -->|"z_hat (predicted state)"| COST

    PERC -->|"z_t, raw_ref, space_epoch"| WD
    WM -->|"z_hat, residual r_t, uncertainty"| CODEC
    COST -->|"cost / surprise signal"| RIVER

    IDX -->|"Active Replay (Arrow Flight)"| WM
    IDX -->|"Historical trajectories (Critique)"| COST
    IDX -->|"MPC rollouts (top-k)"| ACTOR
    COST -->|"energy / predicted cost"| ACTOR
    ACTOR -->|"executed action a_t"| RIVER
    ACTOR -->|"a*"| ENV
```

- **Already has code and tests:** the log, the epochs (`space_epoch`) with the Procrustes fit, the Collapse Watchdog, Active Replay sampling and exact search, all served over Arrow Flight, with a Python client and PyTorch batches.
- **Planned:** the 3-level codec, HNSW/DiskANN, CSR and the rollouts.

What each arrow carries, and what stays outside the database, is in [SPEC-000](docs/specs/00-visao-e-principios.md#onde-o-jepadb-entra-em-um-agente).

## Current state

| Part | Crate | Status |
|---|---|---|
| Types, errors, swappable disk | `jepa-types` | written and tested |
| Log and per-trajectory keys | `jepa-wal` | written; tested with a crash at every disk operation |
| Block and shard bytes | `jepa-format` | written and tested |
| Catalog: epochs, health, adapters | `jepa-catalog` | written and tested |
| Block files | `jepa-storage` | written; tested with a crash at every disk operation |
| Engine: joins everything in a single commit point, and verifies all of it | `jepa-engine` | written; tested with a crash at every disk operation and with `kill -9` |
| Online backup, and restore by opening the copy | `jepa-engine` | written; tested with a crash at every disk operation |
| Data ingestion and collapse watchdog | `jepa-ingest` | written and tested |
| Exact search and replay | `jepa-index-vector`, `jepa-replay` | written, tested and served over the network; replay samples uniformly by default, and prioritized sampling is experimental |
| All of it together, from recording to training batch | `jepa-testkit` | tested with a crash at every disk operation, and with [4 million steps](docs/specs/contas/resultado-carga.txt) |
| Server, command line and Python client | `jepa-server`, `python/` | first version, tested; still growing |
| Simulated machine that fails on purpose | `jepa-testkit` | written, and used by the tests of the other crates |
| Codec, approximate index, rollouts | — | waiting for the [value experiment](docs/specs/10-testes-e-roadmap.md#experimento-de-valor-a-pergunta-que-decide-o-projeto) |

## Try it

It needs Rust and Python 3, and runs on Linux.

```bash
cargo build --release -p jepa-server && export JEPADB_BIN=$PWD/target/release/jepadb
pip install './python[torch]'
python python/examples/video_to_training.py
```

It invents a small video world, trains and freezes a tiny encoder, records what it saw, kills the server halfway through, goes on, checks that every step reads back the same, and trains a predictor with the batches the database delivers. **To use it with your own encoder, start with the [user guide](docs/guide.md)**: recording, training, searching, erasing, backups and errors, with every command tested.

Three smaller ones need no PyTorch and take a few seconds each. Their data is made up, and each one checks its own answer:

| Example | The question it answers |
|---|---|
| [`car.py`](python/examples/car.py) | Have I seen a scene like this, and what did the driver do next? |
| [`farm.py`](python/examples/farm.py) | Which parts of my fields left the expected pattern in the last 3 weeks? |
| [`factory.py`](python/examples/factory.py) | Out of everything the camera saw on this shift, what should I look at? |

```bash
cargo test --workspace            # tests, with the simulated machine that fails on purpose
python3 -I scripts/regras.py      # dependencies, licenses and requirements without a test
```

## Specifications

**Ready** means open to criticism, not approved. **Initial** means it only has the starting text, without numbered requirements.

| Spec | Subject | Status |
|---|---|---|
| [00](docs/specs/00-visao-e-principios.md) | Vision, scope, glossary | ready |
| [01](docs/specs/01-arquitetura.md) | Architecture and write order | ready |
| [02](docs/specs/02-workspace-e-crates.md) | Crates and dependencies | ready |
| [03](docs/specs/03-modelo-de-dados-e-formato.md) | Data model and format | ready |
| [04](docs/specs/04-codec-preditivo.md) | Codec and keyframes | ready |
| [05](docs/specs/05-space-epoch.md) | Epochs and adapters | ready |
| [06](docs/specs/06-collapse-watchdog.md) | Collapse watchdog | ready |
| [07](docs/specs/07-active-replay-e-consultas.md) | Replay, transitions and queries | ready |
| [08](docs/specs/08-durabilidade-e-recuperacao.md) | Durability, catalog, recovery | ready |
| [09](docs/specs/09-api-e-integracao-ml.md) | API, Flight, PyTorch and JAX | initial |
| [10](docs/specs/10-testes-e-roadmap.md) | Value experiment, tests, plan | ready |
| [11](docs/specs/11-reaproveitamento-heraclitusdb.md) | What comes from HeraclitusDB | ready |
| [12](docs/specs/12-indices.md) | Vector and spatiotemporal indexes | ready |
| 13 | Rollouts and divergent pairs | planned |
| 14 | Tiers, compaction, retention, deletion | planned |
| 15 | Security, encryption, auditing, operations | planned |

Also: [decisions and open questions](docs/DECISOES.md), [reviews received](docs/REVISOES.md), [references](docs/REFERENCIAS.md), [calculations and simulations](docs/specs/contas/), [historical documents](docs/base/).

## For reviewers

Point to the requirement ID, for example `JEPA-0001-R1`, and say what fails and in which situation. What needs criticism the most:

1. **The thesis.** Storing latents only pays off with a frozen encoder. Is there an important case outside that?
2. **One commit, with the tensor outside the log** ([01](docs/specs/01-arquitetura.md), [11](docs/specs/11-reaproveitamento-heraclitusdb.md)). Is there a crash that leaves the catalog pointing to missing data?
3. **Divergences P1 to P10** in [DECISOES](docs/DECISOES.md#divergências-registradas).
4. **Cut or refuse** an unreadable tail ([08](docs/specs/08-durabilidade-e-recuperacao.md#cauda-ilegível-cortar-ou-recusar)): is there a case where the rule gets it wrong?

## Contributing

Open an issue with the requirement ID, or a pull request that touches one spec at a time. A new number needs a source or a calculation that anyone can run.

```bash
python3 docs/specs/contas/dimensionamento.py   # standard Python only
python3 docs/specs/contas/simulacoes.py        # needs numpy
```

## License

The database is [GPL-2.0-only](LICENSE), with an [exception](GPL-EXCEPTION.md) that lets you link and distribute it with Apache 2.0 libraries such as Arrow. Whoever distributes the database, modified or not, has to make its source code available under the same license. The Python client, in `python/`, is Apache 2.0, so training code can import it freely. The reasons are in [D1](docs/DECISOES.md#d1-licença).

Copyright (C) 2027 Jose R F Junior
