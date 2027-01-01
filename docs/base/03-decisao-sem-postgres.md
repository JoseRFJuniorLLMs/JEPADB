# Mensagem do dono, 01/01/2027 19:18 (resumo fiel)
Crítica: PostgreSQL ao lado é muleta de MVP e cria escrita dupla (split-brain catálogo x shard, dois domínios de falha, contenção/VACUUM).
Motor nativo, binário único em Rust, zero Postgres:
1. MANIFEST: log binário append-only de metadados (space_epochs, adaptadores Procrustes, lista de shards, métricas do watchdog, status active/quarantined, versão do CSR). Registro com CRC32C + fsync, checkpoints periódicos; recovery ignora registro truncado e apaga shard órfão. Distribuído: Conditional PUT/CAS no object store (modelo Iceberg/Lance) ou Raft embutido (modelo TiKV/Qdrant).
2. Catálogo em RAM lock-free (MVCC/ArcSwap): Arc<CatalogSnapshot> imutável; compactor monta o próximo snapshot, confirma no MANIFEST e troca o ponteiro.
3. Ciclo único com o mesmo relógio lógico (lsn/version_id): WAL (NVMe/io_uring) síncrono para z_t e a_t; MemTable + Watchdog; Flush/Codec Worker (00/01/10, shard imutável, atualiza CSR e DiskANN); MANIFEST confirma shard, época e ponteiro de índice; GC por contagem de referência, só quando nenhum leitor segura o snapshot antigo.
