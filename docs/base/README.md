# Material de partida

Estes quatro textos são a origem do projeto, na ordem em que surgiram. **Vale sempre o mais novo.**

1. [Análise](01-analise.md): por que um banco vetorial comum não serve para JEPA.
2. [Engenharia](02-engenharia.md): dimensionamento, formato, codec, vigia, épocas, consultas e plano em 4 entregas. Citava PostgreSQL, que depois foi recusado.
3. [Sem PostgreSQL](03-decisao-sem-postgres.md): a escrita dupla foi recusada.
4. [HeraclitusDB como motor único](04-decisao-heraclitusdb-motor-unico.md): a decisão que vale hoje.

As specs, em `docs/specs/`, conferem e corrigem estes textos. Onde houver diferença, vale a spec.

## Já visto na leitura, ainda sem spec
- O `Float16` do Arrow não é BF16.
- O codec precisa prever a partir do estado já reconstruído; senão o erro acumula.
- O peso de importância do amostrador precisa da probabilidade real da mistura, não só da prioridade.
- Os limiares e tempos citados (0,92, 45%, menos de 2 ms, menos de 2% de CPU) são hipóteses a medir.
- O que o HeraclitusDB já entrega ainda está sendo conferido no código dele.
