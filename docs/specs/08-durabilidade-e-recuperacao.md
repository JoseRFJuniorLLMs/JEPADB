# SPEC-008 — Durabilidade, WAL, manifesto e recovery

## Fonte de verdade
Log append-only contém registros canônicos. Índices, catálogo materializado, shards e caches são derivados. Manifesto registra publicação/referências; não substitui WAL.

## WAL
Frame: magic, versão, tipo, LSN, event_id, tamanho, payload e checksum. Suportar append/group commit, fsync por write concern, truncamento, checksum inválido, idempotência, rotação e retenção até checkpoint seguro.

Write concern:
- memory: explicitamente efêmero;
- local_sync: WAL sincronizado antes do ACK;
- group_sync: ACK após grupo sincronizado.
Default de produção nunca confirma antes da durabilidade prometida.

## Manifesto e catálogo
Manifest append-only registra publicação de shard/índice, watermark, epoch/adapter, saúde, checkpoint, tombstone/GC e versão do catálogo. Publicação em duas fases: escrever/validar artefatos; depois commitar referência. GC verifica todos os snapshots ativos.

Catálogo usa snapshots MVCC imutáveis. Novo snapshot persiste e comita antes de publicação atômica.

## Recovery
Validar superblock/versões; carregar checkpoint íntegro; verificar manifesto; replay WAL pós-checkpoint; validar referências; reconstruir projeções ausentes ou marcá-las stale; identificar órfãos sem apagar prematuramente; publicar snapshot consistente; abrir ingestão. Corrupção estrutural não é reparada silenciosamente.

## Fault injection
Kill abrupto em cada fronteira de commit, disco cheio, short write, fsync error, bit flip, truncamento, checksum mismatch, compaction concorrente, snapshot antigo e falha de worker. Documentar garantias por SO/filesystem.

## Distribuição
Raft, object store e CAS fora do MVP. Exigem quorum, fencing, split brain, leases, transferência de snapshot e consistência de object store formalmente especificados.
