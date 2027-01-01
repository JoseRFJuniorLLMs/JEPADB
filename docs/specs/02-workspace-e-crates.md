# SPEC-002 — Workspace Rust e crates

## Regras
Workspace independente. Todas as crates internas usam prefixo `jepa-`. Nenhuma crate `heraclitus-*` é dependência obrigatória. Interfaces persistidas e públicas não dependem de layout Rust. Grafo de dependências acíclico. Cada crate tem testes; storage/codec/recovery também têm integração, property tests e fault injection.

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
Todas as crates internas acima serão novas. Não copiar e renomear crates, não criar wrappers vazios e não introduzir dependência git/path do HeraclitusDB. Interoperabilidade futura será adapter opcional com protocolo/formato documentado.
