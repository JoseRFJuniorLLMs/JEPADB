# SPEC-010 — Testes, benchmarks e roadmap

## Testes
Unit: quantização, estatística, IDs e validação. Property: encode/decode, framing, offsets, LSN, idempotência e catálogo. Integration: WAL/manifest/catalog/shards. Recovery: crash injection. Differential: reconstrução vs baseline absoluto. ML quality: recall, trustworthiness, rollout continuity e viés de replay. Fuzz: headers, comprimentos, checksums, payloads, masks. Compatibility: fixtures e rejeição correta de formatos incompatíveis.

## Benchmarks
Informar CPU/RAM/NVMe/SO/Rust/flags/dataset/seed/distribuição/cache/parâmetros/commit. Medir ingest records/s e bytes/s, p50/p95/p99 ACK, flush, storage amplification, bytes por patch/step/trajectory, compressão/erro, decode CPU/GPU, ANN recall@k/latência, replay throughput, custo watchdog e recovery time.

## Baselines
BF16 bruto, Arrow/IPC, Parquet, HDF5, LanceDB quando aplicável, HNSW sobre resumo, codec sem predição e com predição. Mesmos dados, hardware e precisão. Não generalizar um workload.

## Fases
0 contratos, formatos, invariantes e fixtures.  
1 motor durável: WAL, manifest, catalog, storage, recovery, CLI verify.  
2 modelo JEPA: epoch, ingestão, patches/masks/actions, shards e provenance.  
3 codec: keyframes, SQ4 experimental, decoder e error budget.  
4 watchdog e quarentena.  
5 consultas: índices, transições e replay.  
6 Flight/Python/PyTorch/JAX.  
7 fuzz, fault injection, benchmarks, hardening e RC.

## Gate de release
Recovery automatizado, formatos documentados, migração/compatibilidade, fuzz dos parsers críticos, benchmarks reproduzíveis, SBOM, auditoria de dependências e política de segurança. Treinamento de modelos, cluster distribuído e GPU storage obrigatório ficam fora do roadmap inicial.
