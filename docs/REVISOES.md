# Revisões externas

Cada crítica recebida, e o que foi feito. Para apontar um problema, cite o ID do requisito (por exemplo `JEPA-0011-R3`).

## Crítica 1 — 01/01/2027

Feita por outro modelo, que leu o repositório **antes** de existirem specs.

| Ponto | Resposta | Onde |
|---|---|---|
| Não há specs, README nem critérios de aceite | **Já resolvido**, em andamento | [README](../README.md), [specs](specs/) |
| Não há código nem protótipo | **Aceito.** É verdade: o projeto ainda é só especificação | [README](../README.md) |
| Limiares tratados como fatos | **Aceito.** Todos viraram parâmetro com valor inicial e medição | [DECISOES](DECISOES.md), ajuste A21 |
| Codec vago sobre a ordem de reconstrução e sobre quem roda o preditor | **Aceito.** Malha fechada obrigatória; no MVP o banco não roda preditor | [SPEC-004](specs/04-codec-preditivo.md), [D3](DECISOES.md) |
| Float16 do Arrow não é BF16 | **Já resolvido** | [SPEC-003](specs/03-modelo-de-dados-e-formato.md) |
| Peso de importância precisa da mistura real | **Já resolvido**, e conferido em simulação | [SPEC-007](specs/07-active-replay-e-consultas.md) |
| Dependência de capacidades não comprovadas no HeraclitusDB | **Aceito.** Conferido no código e medido; cinco crates servem, as outras não | [SPEC-011](specs/11-reaproveitamento-heraclitusdb.md) |
| Estender quatro crates lá dentro vira remendo frágil | **Aceito.** Nenhuma mudança lá é necessária; versão presa e teste de contrato | [SPEC-011](specs/11-reaproveitamento-heraclitusdb.md) |
| Escopo de anos, não de quatro entregas | **Aceito.** MVP menor, e um experimento que pode encerrar o projeto antes do resto | [SPEC-010](specs/10-testes-e-roadmap.md) |
| Separar banco e treinador | **Aceito** | [D3](DECISOES.md) |
| Contrato do Flight para o replay | **Aceito** | [SPEC-009](specs/09-api-e-integracao-ml.md) |
| Provar em um domínio concreto | **Aceito em parte.** O I-JEPA-Agro tem imagens paradas: não prova replay no tempo nem rollout. Precisa de um segundo conjunto | [SPEC-010](specs/10-testes-e-roadmap.md) |
| Quando recodificar e quando o adaptador basta | **Aceito** | [SPEC-005](specs/05-space-epoch.md) |
| Usar o HeraclitusDB como motor único | **Superado.** O dono decidiu por banco separado que reaproveita crates | [DECISOES](DECISOES.md) |
| *Issues* e *milestones* públicos | **Não feito.** Depende do dono | — |
