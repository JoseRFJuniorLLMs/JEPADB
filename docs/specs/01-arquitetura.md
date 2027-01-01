# SPEC-001 — Arquitetura geral

## Arquitetura
JEPADB é um motor único. O log é fonte de verdade; catálogo, shards e índices são projeções versionadas e reconstruíveis.

```text
SDK Rust / Python / PyTorch / JAX
             |
        API / Query
             |
  Planner + Replay + Retrieval
             |
 Epoch Registry | Watchdog | Codec
             |
 Ingest -> MemTable -> WAL -> Immutable Log
             |                       |
         Hot Buffer              Shard Builder
                                      |
                   Patch Store + Transition Graph
                                      |
                Vector Index + Spatial/Temporal Index
                                      |
                    Manifest + Catalog Snapshots
```

## Escrita
1. Validar schema, dimensões, dtype, máscara e epoch.
2. Validar proveniência e referências de modelo.
3. Reservar LSN e IDs.
4. Serializar registro canônico.
5. Acrescentar ao WAL e sincronizar conforme write concern.
6. Publicar no MemTable e buffer.
7. Atualizar estatísticas do Watchdog.
8. Responder somente após durabilidade exigida.
9. Workers constroem shards e índices derivados.
10. Manifest publica artefatos e snapshot de catálogo atomicamente.

A consulta distingue dados duráveis ainda não indexados de dados materializados.

## Leitura
Leitor fixa snapshot MVCC, resolve epoch/shards/índices visíveis, busca candidatos, aplica filtros, reconstrói keyframes/resíduos, valida checksums e retorna payload, proveniência e estado de reconstrução. GC não remove artefatos referenciados por snapshots ativos.

## Consistência
- WAL/registro canônico: forte conforme write concern.
- Catálogo: snapshot MVCC publicado atomicamente.
- Índices: eventual, com watermark LSN.
- Watchdog: decisão de elegibilidade versionada e rastreável.
- Replay: apenas shards elegíveis e watermark explícito.
- Object store distribuído: fora do MVP.

## Identidade e ordenação
Todo registro tem LSN, event_id, trajectory_id, step_index, space_epoch_id, model_bundle_id, ingest_time e timestamp de origem opcional. Timestamp de parede não define causalidade.

## Backpressure
Buffer limitado por bytes/tempo. Sob saturação, aplicar backpressure ou erro explícito; nunca descartar silenciosamente. Expor tamanho de fila, atraso e watermark.
