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

## Ajuste do dono, 01/01/2027

**Banco separado, usando o que já está pronto do HeraclitusDB.** Isto corrige as decisões 2, 3 e 11: o JEPADB continua um produto próprio, mas pode depender de crates do HeraclitusDB quando elas servirem sem torcer o modelo do JEPA. A lista, crate por crate, virá na spec de reaproveitamento.

Em aberto: o HeraclitusDB é GPL-2.0. Ligar uma crate dele ao JEPADB leva essa licença junto, a menos que o autor libere o que é só dele sob outra licença.
