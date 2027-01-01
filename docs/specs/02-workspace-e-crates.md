# SPEC-002 — Workspace Rust e crates

## Regras
Workspace independente. Todas as crates internas usam prefixo `jepa-`. Nenhuma crate `heraclitus-*` é dependência ([SPEC-011](11-reaproveitamento-heraclitusdb.md)). Interfaces persistidas e públicas não dependem de layout Rust. Grafo de dependências acíclico. Cada crate tem testes; storage/codec/recovery também têm integração, property tests e fault injection.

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
Tudo. Não copiar e renomear crates, e não criar wrappers vazios. *(Texto ajustado pela decisão do dono de 01/01/2027, [H6](../DECISOES.md#histórico-da-arquitetura).)*

---

# Detalhamento

## As crates do MVP

> **Proposta P5** ([DECISOES](../DECISOES.md#divergências-registradas)). A lista acima é o mapa final. Crate sem código é custo sem uso: as outras nascem quando houver o que pôr nelas.

| Crate | Junta, do mapa final | O que faz no MVP |
|---|---|---|
| `jepa-types` | `jepa-types` | IDs, erros, codec binário, época, interfaces; disco, relógio e sorteio trocáveis |
| `jepa-format` | `jepa-format`, `jepa-codec` | Bytes do bloco e do shard. Não abre arquivo |
| `jepa-wal` | `jepa-wal`, `jepa-manifest` | O log, único ponto de commit, e as chaves por trajetória |
| `jepa-storage` | `jepa-storage` | Shards: acrescentar, ler por faixa, recuperar, coletar |
| `jepa-catalog` | `jepa-catalog`, `jepa-epoch` | Eventos, retrato imutável, épocas, saúde, anotações. Não abre arquivo |
| `jepa-engine` | — | Junta as de cima: ordem da escrita, recuperação, leitura, *checkpoint*, `verify` |
| `jepa-ingest` | `jepa-ingest`, `jepa-memtable`, `jepa-watchdog` | Validação, fila com teto, vigia |
| `jepa-replay` | `jepa-replay`, `jepa-transition` | Janelas, prioridades, pesos |
| `jepa-index-vector` | `jepa-index-vector` | Uma coleção por época e papel; busca exata |
| `jepa-server` | `jepa-server`, `jepa-flight`, `jepa-query`, `jepa-cli` | Flight, API, comandos |
| `jepa-testkit` | `jepa-testkit`, `jepa-bench` | Mundo sintético, máquina que falha, medidas |

```text
jepa-types ─┬─ jepa-wal
            ├─ jepa-format ── jepa-storage
            └─ jepa-catalog
                   └─ jepa-engine ─┬─ jepa-ingest
                                   ├─ jepa-replay, jepa-index-vector
                                   └─ jepa-server
```

`jepa-engine` não estava no mapa: alguém precisa garantir a ordem entre arquivo e evento, e nenhuma das outras conhece as duas partes.

O cliente Python (`jepa-python`) começa como pacote Python puro sobre `pyarrow`, sem ligar Rust.

## Dependências externas

O que não está aqui não entra sem motivo escrito. A versão exata de cada uma está no `Cargo.lock`, e o CI recusa licença que não seja permissiva.

| Crate | Licença | Por quê |
|---|---|---|
| `half` | MIT ou Apache-2.0 | BF16 e binary16 |
| `crc32c` | MIT ou Apache-2.0 | Checksum rápido |
| `blake3` | CC0-1.0 ou Apache-2.0 | Identidade do bloco, corrente do log |
| `chacha20poly1305`, `zeroize` | Apache-2.0 ou MIT | Cifra; apagar chave da memória |
| `getrandom` | MIT ou Apache-2.0 | Chaves e *nonces* |
| `prost`, `tonic` | Apache-2.0, MIT | Mensagens e gRPC, só no servidor |
| `arrow`, `arrow-flight` | Apache-2.0 | Entrega de lotes, só no servidor |
| `tokio` | MIT | Rede, só no servidor |
| `proptest`, `tempfile` | MIT ou Apache-2.0 | Só nos testes |

## Requisitos

- **JEPA-0002-R1** O grafo de dependências DEVE ser acíclico, conferido no CI com `cargo metadata`.
- **JEPA-0002-R2** O CI DEVE recusar licença fora da lista aceita (`scripts/regras.py`).
- **JEPA-0002-R3** Nenhuma crate nova DEVE ser criada sem código e teste.
- **JEPA-0002-R4** O workspace NÃO DEVE ter `unsafe`. Exceção só com medida que a pague, registrada em [DECISOES](../DECISOES.md).
- **JEPA-0002-R5** O conjunto DEVE compilar no Rust estável fixado em `rust-toolchain.toml`.

## Critérios de aceitação

- O CI roda as verificações de ciclo, licença e `unsafe`, e falha quando se insere de propósito uma violação de cada (cobre JEPA-0002-R1, JEPA-0002-R2, JEPA-0002-R3, JEPA-0002-R4 e JEPA-0002-R5).

## Questões em aberto

- **Q1. `mmap` na leitura?** Exige `unsafe`, e um arquivo encurtado por fora derruba o processo. Recomendação: leitura por posição até uma medida mostrar que não basta.
