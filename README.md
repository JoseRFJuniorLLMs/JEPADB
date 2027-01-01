<p align="center">
  <img src="docs/assets/jepadb-logo.png" alt="JEPADB, Joint-Embedding Predictive Database" width="420">
</p>

# JEPADB

**JEPA-native database for latent states, predictive transitions and world-model memory.**

JEPADB é um SGBD autônomo em Rust para armazenar, reconstruir, consultar e fornecer experiências latentes de arquiteturas JEPA e world models.

O projeto possui workspace, crates, APIs, formatos e ciclo de release próprios. O HeraclitusDB é referência de engenharia para durabilidade, log append-only, recuperação, proveniência, índices e entrega de dados; não é dependência interna obrigatória. Todas as crates internas do JEPADB serão novas e implementadas com contratos próprios.

## Princípio
JEPA não produz apenas vetores: produz observações latentes, grades de patches, máscaras, previsões, ações, resíduos, incerteza e transições temporais. JEPADB trata esses elementos como dados nativos.

## Documentação normativa
- [00 — Visão e princípios](docs/specs/00-visao-e-principios.md)
- [01 — Arquitetura](docs/specs/01-arquitetura.md)
- [02 — Workspace e crates](docs/specs/02-workspace-e-crates.md)
- [03 — Modelo de dados e formato](docs/specs/03-modelo-de-dados-e-formato.md)
- [04 — Codec preditivo](docs/specs/04-codec-preditivo.md)
- [05 — Space Epoch](docs/specs/05-space-epoch.md)
- [06 — Collapse Watchdog](docs/specs/06-collapse-watchdog.md)
- [07 — Active Replay e consultas](docs/specs/07-active-replay-e-consultas.md)
- [08 — Durabilidade e recuperação](docs/specs/08-durabilidade-e-recuperacao.md)
- [09 — API e integração ML](docs/specs/09-api-e-integracao-ml.md)
- [10 — Testes e roadmap](docs/specs/10-testes-e-roadmap.md)
- [Decisões arquiteturais](docs/DECISOES.md)

**Estado:** especificação reescrita; implementação, testes e benchmarks ainda não realizados. Números de throughput, latência, compressão e custo são hipóteses até medição reproduzível.
