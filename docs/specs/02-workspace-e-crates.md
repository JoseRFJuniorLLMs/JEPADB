# SPEC-002 — Workspace Rust e crates

## Regras
Workspace independente. Todas as crates internas usam prefixo `jepa-`. Crates `heraclitus-*` são dependência só onde a [SPEC-011](11-reaproveitamento-heraclitusdb.md) autoriza, atrás de interface própria. Interfaces persistidas e públicas não dependem de layout Rust. Grafo de dependências acíclico. Cada crate tem testes; storage/codec/recovery também têm integração, property tests e fault injection.

## Crates novas

| Crate | Responsabilidade |
|---|---|
| `jepa-types` | IDs, tipos JEPA, descritores de tensor, máscaras e erros |
| `jepa-format` | framing, codecs binários, checksums e versões |
| `jepa-manifest` | manifesto append-only e snapshots |
| `jepa-wal` | WAL, LSN, group commit e replay |
| `jepa-catalog` | catálogo MVCC de epochs, modelos, fontes, shards e índices |
| `jepa-storage` | arquivos imutáveis, blobs, mmap e lifecycle |
| `jepa-memtable` | buffer de escrita, ordenação e flush |
| `jepa-ingest` | validação, idempotência, lotes e backpressure |
| `jepa-epoch` | registro de modelos, compatibilidade e adapters |
| `jepa-codec` | keyframes, predição, resíduos, quantização e decode |
| `jepa-watchdog` | estatísticas, detecção, score e quarentena |
| `jepa-index-vector` | ANN/HNSW sobre resumos e âncoras |
| `jepa-index-spacetime` | recorte espaço-temporal e endereçamento de patches |
| `jepa-transition` | grafo de transições e CSR |
| `jepa-replay` | Active Replay, prioridades e importance weights |
| `jepa-query` | parser, planner e executor |
| `jepa-flight` | Arrow Flight e streaming |
| `jepa-server` | daemon, configuração e composição |
| `jepa-client` | cliente Rust e transporte |
| `jepa-cli` | init, inspect, verify, compact e benchmark |
| `jepa-python` | bindings PyO3 e integração ML |
| `jepa-testkit` | geradores, fixtures e falhas simuladas |
| `jepa-bench` | harness e datasets sintéticos |

## Direção das dependências
Fundação: types -> format -> wal/manifest -> catalog/storage -> memtable/ingest.  
JEPA: epoch -> codec/watchdog -> ingest.  
Consulta: transition/indexes -> replay -> query.  
Produto: flight/client/server -> cli/python.

A direção final será validada por `cargo metadata` e teste automatizado contra ciclos.

## O que é aproveitado do HeraclitusDB
Decisões e experiência de engenharia: log append-only como fonte de verdade, WAL/LSN, checksums, catálogo MVCC, índices derivados, IDs estáveis, proveniência, Arrow Flight, property tests, fault injection e benchmarks por workload.

## O que será reimplementado
O que é próprio do JEPA. Não copiar e renomear crates, e não criar wrappers vazios. O log, a cifra, as vistas e o HNSW vêm do HeraclitusDB por dependência git presa pela tag, sem caminho local. *(Texto ajustado pela decisão do dono de 01/01/2027.)*

---

# Detalhamento

## MVP com dez crates

> **Proposta P5** ([DECISOES](../DECISOES.md#divergências-registradas)). A lista acima é o mapa final. Crate sem código é custo sem uso: as outras nascem quando houver o que pôr nelas.

| Crate | Junta, do mapa final | O que faz no MVP | Usa do HeraclitusDB |
|---|---|---|---|
| `jepa-types` | `jepa-types` | IDs, descritores, erros | — |
| `jepa-format` | `jepa-format`, `jepa-codec` | Bloco, shard, BF16, SQ4, delta | — |
| `jepa-wal` | `jepa-wal`, `jepa-manifest` | Eventos do catálogo, ordem arquivo → evento, políticas de escrita | `heraclitus-log`, `-core`, `-crypto` |
| `jepa-catalog` | `jepa-catalog`, `jepa-epoch` | Retrato em RAM, versões, épocas, adaptadores | `heraclitus-views` |
| `jepa-storage` | `jepa-storage` | Arquivos, leitura por faixa, coleta | — |
| `jepa-ingest` | `jepa-ingest`, `jepa-memtable`, `jepa-watchdog` | Validação, fila, vigia | — |
| `jepa-replay` | `jepa-replay`, `jepa-transition` | Janelas, prioridades, pesos | — |
| `jepa-index-vector` | `jepa-index-vector` | Uma instância por época; começa exata | `heraclitus-index-vector` |
| `jepa-server` | `jepa-server`, `jepa-flight`, `jepa-query`, `jepa-cli` | Flight, API, comandos | — |
| `jepa-testkit` | `jepa-testkit`, `jepa-bench` | Geradores, falhas, medidas | — |

O cliente Python (`jepa-python`) começa como pacote Python puro sobre `pyarrow`, sem ligar Rust. Isso o mantém fora da GPL ([D1](../DECISOES.md#d1-licença)).

`jepa-wal` não é wrapper vazio: é ela que traduz registro em evento, garante a ordem de publicação e isola a dependência.

## Dependências externas

Versão e licença lidas no crates.io em 2027-01-01.

| Crate | Versão | Licença | Por quê |
|---|---|---|---|
| `half` | 2.7.1 | MIT ou Apache-2.0 | BF16 e binary16 |
| `crc32c` | 0.6.9 | MIT ou Apache-2.0 | Checksum rápido |
| `blake3` | 1.8.9 | CC0-1.0 ou Apache-2.0 | Identidade do bloco |
| `chacha20poly1305` | 0.11.0 | Apache-2.0 ou MIT | Cifra do bloco |
| `zstd` | 0.14.6 | BSD-3-Clause | Comparação no codec |
| `prost`, `tonic` | 0.14.6, 0.14.11 | Apache-2.0, MIT | Mensagens e gRPC |
| `arrow`, `arrow-flight` | 60.3.0 | Apache-2.0 | Entrega de lotes |
| `tokio` | 1.55.1 | MIT | Rede |
| `roaring` | 0.12.0 | MIT ou Apache-2.0 | Conjuntos de linhas |
| `rand_chacha` | 0.10.1 | MIT ou Apache-2.0 | Sorteio reproduzível |
| `object_store` | 0.14.3 | MIT/Apache-2.0 | Camada fria, depois do MVP |
| `diskann` | 0.64.0 | MIT | Índice em disco, se for preciso |
| `tracing` | 0.1.45 | MIT | Registro de eventos |
| `proptest`, `criterion`, `loom` | 1.12.0, 0.8.2, 0.7.3 | MIT ou Apache-2.0; `loom` MIT | Testes e medidas |

As dependências só sob Apache-2.0 exigem, ao lado da GPL 2.0, a mesma exceção que o HeraclitusDB usa.

## Requisitos

- **JEPA-0002-R1** O grafo de dependências DEVE ser acíclico, conferido no CI com `cargo metadata`.
- **JEPA-0002-R2** O CI DEVE recusar licença fora da lista aceita (`cargo deny`).
- **JEPA-0002-R3** Nenhuma crate nova DEVE ser criada sem código e teste.
- **JEPA-0002-R4** `unsafe` DEVE ficar só em `jepa-format` e `jepa-storage`, com justificativa escrita em cada uso.
- **JEPA-0002-R5** O conjunto DEVE compilar no Rust estável fixado em `rust-toolchain.toml`.

## Critérios de aceitação

- O CI roda as verificações de ciclo, licença e `unsafe`, e falha quando se insere de propósito uma violação de cada (cobre JEPA-0002-R1, JEPA-0002-R2, JEPA-0002-R3, JEPA-0002-R4 e JEPA-0002-R5).

## Questões em aberto

- **Q1. `heraclitus-log` traz `tokio`.** Recomendação: aceitar; isolar em `jepa-wal`.
