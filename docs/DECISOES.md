# Decisões arquiteturais

1. **Projeto independente:** JEPADB é novo SGBD/repositório, não módulo incorporado ao HeraclitusDB.
2. **Heraclitus como referência:** aproveitar experiência de log, WAL, recovery, catálogo, índices derivados, proveniência e Flight; não depender de suas crates.
3. **Crates novas:** todas as crates internas JEPADB serão escritas como projeto próprio; sem copiar/renomear nem wrappers vazios.
4. **Sem PostgreSQL:** catálogo e durabilidade pertencem ao motor, sem escrita dupla.
5. **Log como fonte de verdade:** shards, catálogo materializado e índices são derivados.
6. **Epoch explícito:** não comparar espaços latentes incompatíveis silenciosamente.
7. **Codec honesto:** quantização declara erro; predictor ausente/incompatível gera erro/fallback explícito.
8. **ANN em resumos/âncoras:** patch index global não é default.
9. **Distribuição fora do MVP:** Raft/object-store só após especificação de consistência.
10. **Números são hipóteses:** limiares, compressão, latência e overhead precisam ser medidos.
11. **Interoperabilidade opcional:** import/export/adapters documentados não significam compartilhar crates ou formato privado.
