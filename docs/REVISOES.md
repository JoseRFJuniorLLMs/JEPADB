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

## Crítica 2 — 01/01/2027

Feita pelo ChatGPT, a pedido do dono, sobre o `main` com `jepa-storage` recém-chegado. Leu o código e as specs; não rodou os testes.

| Ponto | Resposta | Onde |
|---|---|---|
| 3.1. O último registro confirmado, estragado junto com uma queda de energia, pode ser cortado como cauda | **Aceito. Era defeito**, contra o JEPA-0008-R2, e um teste o mostrou. A marca de durabilidade agora vai ao disco antes da resposta | [SPEC-008](specs/08-durabilidade-e-recuperacao.md#a-marca-de-durabilidade) |
| Teste: queda logo depois da confirmação | **Já havia**: queda em cada operação de disco, no log, nos arquivos e agora no banco inteiro | `jepa_0008_r1_queda_em_cada_operacao_do_banco` |
| Teste: estrago do último registro confirmado | **Feito.** Falhava antes do conserto | `jepa_0008_r2_ultimo_confirmado_estragado_na_queda_e_recusado` |
| Teste: `fsync` que falha, seguido de encerramento abrupto | **Já havia**, e tinha achado um defeito antes desta crítica | `jepa_0008_r4_...`, e `Fault::Error` em cada operação |
| Teste: reinício, seguido de outra falta de energia | **Já havia**: toda queda do simulador cai de novo na reabertura | `crash_everywhere`, em `jepa-testkit` |
| Teste: marca e último registro estragados juntos | **Feito.** Não dá para distinguir de uma queda no meio da escrita; a abertura passou a dizer depois de que LSN não garante nada | `marca_e_registro_estragados_juntos_nao_passam_em_silencio` |
| 3.2. Não há cadeia completa, da entrada à entrega ao treinador | **Feito.** Grava pela entrada, cai em cada uma das 391 operações de disco, reabre, retoma, passa pelo vigia, busca e sorteia, e cada passo entregue é comparado com o que foi mandado. Juntar as partes mostrou dois defeitos, já consertados: a fonte que parava sem encher a janela nunca era avaliada, e registrar a entrega de um lote mudava a tabela do sorteio | `crates/jepa-testkit/tests/cadeia.rs` |
| 3.3. Active Replay precisa provar valor, com cinco braços e o mesmo orçamento | **De acordo**, é o JEPA-0010-R1. O piloto rodou e fixou as escolhas antes da comparação | [SPEC-010](specs/10-testes-e-roadmap.md) |
| 3.4. Falta um exemplo real com *encoder*, banco e treinador | **Feito**, com mundo inventado: vídeo, *encoder* treinado e congelado, banco com `kill -9` no meio, e um preditor que aprende com as janelas do replay. Mostra que as peças se encaixam, não que o modelo é bom | [`video_to_training.py`](../python/examples/video_to_training.py) |
| 4. Manter a franqueza do README | **De acordo.** Número só com medida e comando | [README](../README.md) |
| 6. Não começar codec SQ4, índice aproximado, *rollouts* nem distribuição antes do experimento | **De acordo**, já era a regra | [SPEC-010](specs/10-testes-e-roadmap.md) |
| Notas de 3 a 9 por área | **Registradas como opinião**, e não como medida | — |
