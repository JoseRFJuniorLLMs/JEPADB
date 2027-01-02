# SPEC-007 — Active Replay, transições e consultas

## Grafo
Aresta registra origem/destino, ação aplicada, delta temporal, epoch/bundle, surpresa, incerteza e provenance/quality state. É uma transição observada, não prova causalidade. Grafo é derivado do log.

## Active Replay
Sampler combina surpresa, incerteza, novidade, recência e diversidade com cobertura por fonte, domínio, trajetória e epoch. A distribuição de amostragem real q(i) deve considerar toda a mistura. Importance weight deriva da razão p(i)/q(i), com clipping configurável e versionado; p e q fazem parte da ReplayPolicy.

Evitar viés com teto por fonte/domínio, diversidade mínima, estratificação temporal, controle de repetição, exclusão de quarentena, cold-start, limites de peso e seed reproduzível.

## Consultas MVP
GetExperience, GetTrajectory(range), GetLatentStep, SearchSimilar(summary, epoch, filters, top_k), GetSpatialTemporalWindow, GetTransitions, SampleReplay, Reconstruct e ExplainProvenance.

## Busca
ANN opera por padrão sobre scene/slot summaries ou anchors, nunca sobre todos os patches indiscriminadamente. Índices são particionados por epoch. Patch-level search é explícita e workload-driven.

## Rollout retrieval
Buscar candidatos no epoch permitido; filtrar saúde/metadados; comparar compatibilidade de ação; seguir transições observadas; validar continuidade; reconstruir patches sob demanda; retornar provenance, surprise e uncertainty.

## Explain plan
Expor snapshot/catalog version, epochs, índices/watermarks, filtros pushdown, bytes lidos, candidatos, custo de reconstrução, latência por etapa e motivos de descarte/quarentena.

---

# Detalhamento

**Estado:** em implementação, na crate `jepa-replay`. A busca fica na [SPEC-012](12-indices.md), e as chamadas de rede na [SPEC-009](09-api-e-integracao-ml.md).

## O problema, com um exemplo

Um robô grava 10 mil janelas. Em 9.900 ele anda no corredor; em 100 encosta em alguma coisa. Sorteando por igual, o treino vê um contato a cada 100 janelas.

Dar preferência ao que o modelo erra resolve isso, e cria dois problemas:

1. **Viés.** O modelo passa a achar que o mundo é feito de contatos. Corrige-se com um **peso**: a janela que saiu o dobro de vezes vale metade na perda.
2. **Ruído.** Uma TV ligada ao fundo é imprevisível. O modelo sempre erra ali, e nunca aprende. Quem olha só o erro enche o lote de TV.

## Janela

Uma **janela** são `window_len` passos seguidos da mesma trajetória, época e papel. Os `context_len` primeiros são só contexto; a prioridade vem dos outros, que são os que se prevê. Para prever `z[t+1]` de `z[t]` e da ação: 2 e 1.

Janela não atravessa buraco de captura nem trecho fora do replay. Atravessa a divisa entre dois blocos ou dois segmentos, se os passos forem seguidos.

**A transição não é gravada à parte.** O passo `t+1` já traz em `action_in` a ação que saiu de `t`. Um grafo só é preciso para ramos e ligações explícitas, e isso é da fase 6.

## O padrão é sortear por igual

**A política padrão é `uniform`: toda janela boa tem a mesma chance.** A prioridade descrita abaixo é **experimental** e fica desligada: só entra quando alguém pede a política `jepadb` pelo nome.

O motivo é o [experimento de valor](../../experimentos/valor/RESULTADO.md) de 01/01/2027. Em dado sintético, com 20 repetições, escolher pela prioridade terminou com o mesmo erro que sortear por igual (+0,0 %, de −0,2 % a +0,3 %), e usar em mais treino a conta de medir o erro rendeu +3,8 %. Ele não condena a ideia: naquele mundo nem quem sabia a resposta ganhou. Falta o teste com dado real.

O que não depende de prioridade vale nas duas: lote que se repete pela semente, quarentena fora, peso e chance de cada janela, e saber quem treinou com o quê.

## Prioridade (experimental)

O treinador manda, por passo: surpresa, incerteza e ganho de aprendizado ([SPEC-003](03-modelo-de-dados-e-formato.md)). O banco só combina:

```text
valor(passo)   = surpresa × incerteza          regra padrão
               | surpresa × max(ganho, 0)
               | surpresa                      só para comparar: persegue ruído
valor(janela)  = média dos passos a prever que têm sinal
x              = min(valor / teto, 1)          teto = quantil clip_quantile dos valores
prioridade     = (x + floor)^omega
```

O **produto**, e não a soma, é o que barra a TV: erro alto com incerteza zero dá zero ([A18](../DECISOES.md#ajustes-feitos-nas-análises-de-partida)). O teto pelo quantil impede que um único valor absurdo achate todos os outros.

**Janela sem sinal fica com a prioridade média.** Dado novo não some, nem passa na frente: quem garante que ele seja visto é a parte de recentes. O [PER](../REFERENCIAS.md#per) dá ao item novo a prioridade máxima; aqui isso encheria o lote de dado velho nunca avaliado.

**Teto por fonte.** Na parte de prioridade, nenhuma fonte recebe mais que `source_boost` vezes a fatia que teria no sorteio por igual. O que ela perde é repartido entre as outras.

## Mistura da política `jepadb` (experimental)

| Parte | Inicial | Como escolhe | Para quê |
|---|---|---|---|
| `priority` | 50 % | proporcional à prioridade | O que mais ensina |
| `recent` | 30 % | igual, entre as janelas mais novas | O mundo mudou |
| `anchors` | 20 % | igual, entre as âncoras | Não esquecer |
| `uniform` | 0 | igual, entre todas | Limitar o peso |
| `trajectory` | 0 | trajetória por igual, depois janela | Comparação |

**Âncora** é um passo que alguém escolheu para estar sempre no treino. **Se ninguém escolheu nenhuma, a fatia dela vira `uniform`.** É o recomendado: com ao menos uma fatia `u` saindo de todo o acervo, nenhum peso passa de `1/u`, aqui 5. É o componente defensivo da [amostragem por mistura](../REFERENCIAS.md#mistura-defensiva). Com âncoras fixas esse teto some, e uma janela de prioridade baixa pode sair com peso grande.

**Recente** se mede pelo LSN do último passo da janela: entram os commits mais novos até juntar `recent_windows`. O LSN é o da primeira gravação. A compactação não o muda, senão dado velho voltaria a parecer novo.

## Chance e peso

A chance de uma janela soma **todas** as partes que podem escolhê-la, e não só a que escolheu:

```text
q(i) = s_pri · pri(i)/soma + s_rec · [i recente]/R + s_anc · [i âncora]/A + s_uni/N + s_tra/(M · n(traj))
w(i) = ( p(i) / q(i) )^beta            p(i) = 1/N, ou 1/(M · n(traj))
```

Com `beta = 1` e sem corte, a média ponderada do lote é, na média de muitos lotes, a média do acervo. O peso vai **cru**. O PER divide pelo maior peso do lote, e isso muda de lote para lote: traz viés de volta.

Medido com dado sintético ([saída](contas/resultado-replay.txt), V1), no pior caso, em que o que se mede cresce com a prioridade:

| Peso | Viés pela conta | Viés em 20 mil lotes |
|---|---|---|
| Com a chance da mistura | 0,00 % | +0,06 % ± 0,08 |
| Só com a chance da prioridade | −5,56 % | −5,53 % ± 0,05 |
| Sem peso | +14,79 % | +14,85 % ± 0,13 |

E a TV ruidosa, 1 fonte em 20, com surpresa dez vezes maior (V2): por igual ela leva 5,0 % do lote; só com surpresa, 34,2 %; com o teto por fonte, 20,0 %; com o padrão, 3,2 %.

Isto mostra que **a conta está certa**, não que o treino melhora. Quem responde isso é o experimento de valor ([SPEC-010](10-testes-e-roadmap.md)), e até aqui ele não mostrou ganho. Por isso o padrão é sortear por igual.

## Repetir um lote

A **tabela** é imutável: as janelas, as prioridades e a política, tiradas de uma versão do catálogo. Um lote é função só de (tabela, semente, número do lote, tamanho).

- **As prioridades viram inteiros**, de 1 a 2³⁰, antes do sorteio. Somar inteiros dá o mesmo em qualquer ordem e máquina; somar `f32`, não.
- **Nada é arredondado no sorteio.** A divisão do lote entre as partes usa uma régua deslocada por um sorteio só. Cada parte recebe a sua fatia para cima ou para baixo, e a média é exata, até em lote de uma janela.
- **Dentro de cada parte o sorteio é por faixas iguais**, na ordem de trajetória e passo. Isso espalha o lote pelo acervo e diminui a repetição, sem mudar a chance de ninguém.
- Os números saem do BLAKE3 estendido, com a semente como chave.
- **Os lotes não dependem um do outro.** Dá para pedir o de número 1.000 direto, retomar um treino, ou dar os pares a um processo e os ímpares a outro.

O `table_id` é o BLAKE3 das janelas, das prioridades e da política, e **não leva o LSN**. Se levasse, registrar a entrega de um lote, que também é um evento do log, já daria outra tabela, e o treino interrompido não voltaria ao lote em que estava. O LSN do retrato vai ao lado, para saber de onde a tabela saiu. O expoente `omega` usa a biblioteca matemática da máquina, que pode variar na última casa: se variar, o `table_id` sai diferente, e a diferença aparece em vez de passar.

Não é preciso guardar os lotes entregues. Com o `table_id`, a semente e quantos foram, o banco refaz o sorteio e diz **quais lotes usaram um trecho** que depois entrou em quarentena.

A entrega também pode ir para o catálogo, com os passos de cada lote: é o caminho que responde sem ter de refazer a tabela.

## De onde a tabela sai

Do **retrato do catálogo**, e de mais nada: segmentos e saúde, buracos, o commit de cada bloco, a origem da trajetória. Os valores medidos vêm do log, com a chave pedida; onde duas anotações se cruzam, vale a mais nova. Reabrir o banco dá a mesma tabela enquanto nenhum passo, medida ou saúde deste espaço mudar.

## Quando a tabela muda

Sinal novo, trecho novo ou mudança de saúde só valem na **próxima** tabela. Montar uma custa pouco: 1,4 s para 9,85 milhões de janelas, e 41 MiB (V3). Sortear um lote de 256 leva 0,24 ms. Os números são de uma máquina virtual de 4 núcleos, uma execução.

## Modo de pré-treino

Com o *encoder* ainda mudando, latente gravado não serve de alvo ([SPEC-000](00-visao-e-principios.md)). Nesse modo só entram trechos com mídia de origem, e o lote sai marcado para entregar referência à mídia, e nunca latente.

## Parâmetros

| Nome | Inicial | Como ajustar |
|---|---|---|
| `replay.window_len`, `replay.context_len` | do cliente | Pela tarefa |
| `replay.policy` | `uniform` | A `jepadb` é experimental. As linhas abaixo, menos `beta` e `max_weight`, só mudam algo nela |
| `replay.omega` | 0,6 | Valor do PER na variante proporcional. Experimento de valor |
| `replay.floor` | 0,01 | Fração do teto. Menor: peso máximo maior quando não há `uniform` |
| `replay.clip_quantile` | 0,99 | Olhar a cauda dos sinais reais |
| `replay.source_boost` | 4 | Quanto do lote vai para a maior fonte |
| `replay.recent_windows` | 100.000 | Cerca de 8 minutos de 20 fluxos a 10 passos por segundo. Em acervo pequeno, baixar: se cobrir tudo, "recente" não quer dizer nada |
| `replay.beta` | 1 | O PER sobe de 0,4 a 1 ao longo do treino. Começamos sem viés |
| `replay.max_weight` | sem corte | Só se o treino ficar instável |

Todos entram na identidade da política (`policy_id`).

## Treinar ao vivo

O vigia só julga uma fonte que continua gravando quando a janela dele enche: 2.048 passos, com os valores iniciais. A 10 passos por segundo são três minutos e meio até um passo novo poder ser sorteado, e para um robô que aprende enquanto anda isso é tarde. Na [comparação ao vivo](../../experimentos/ao_vivo/RESULTADO.md), um script sobre arquivos levou 0,1 s, porque não confere nada.

`include_unjudged` põe na tabela também o que está `unknown`. É quem treina que escolhe, a cada pedido:

| | O padrão | Com `include_unjudged` |
|---|---|---|
| Passo novo pode ser sorteado | Depois de o vigia julgar | Assim que está no disco |
| Vetor ruim no treino | Não entra | Pode entrar, até o vigia reprovar. Daí em diante sai dos lotes, no meio do mesmo treino |
| Saber o que ele estragou | Não se aplica | O log diz que lotes usaram o trecho (JEPA-0007-R11) |
| Trecho em quarentena | Não entra | Não entra |

A opção faz parte da identidade da política: as duas tabelas nunca se confundem.

## Requisitos

- **JEPA-0007-R1** Toda janela DEVE ter passos seguidos, presentes e elegíveis, da mesma trajetória, época e papel. Entrada que contradiz isso DEVE dar erro, e não ser pulada.
- **JEPA-0007-R2** A chance devolvida DEVE somar todas as partes da mistura e DEVE ser a usada no sorteio. O banco NÃO DEVE descartar nem trocar janela depois de sorteada, porque isso muda a chance sem aviso.
- **JEPA-0007-R3** Toda janela elegível DEVE ter chance maior que zero. Política que não alcança todo o acervo DEVE ser recusada.
- **JEPA-0007-R4** Com `beta = 1` e sem corte, o peso DEVE tirar todo o viés em relação à distribuição declarada. O lote DEVE dizer quantos pesos foram cortados.
- **JEPA-0007-R5** A mesma tabela, semente, número e tamanho DEVEM dar o mesmo lote, em qualquer máquina e em qualquer ordem de pedido.
- **JEPA-0007-R6** Quem não diz a política DEVE receber a `uniform`. A política `jepadb` NÃO DEVE usar surpresa sozinha. Janela sem sinal DEVE ficar com a prioridade média.
- **JEPA-0007-R7** Uma tabela DEVE usar sinais de uma só chave (`bundle`, horizonte, política de máscara), e a chave DEVE fazer parte da identidade dela.
- **JEPA-0007-R8** Na parte de prioridade, nenhuma fonte DEVE receber mais que `source_boost` vezes a sua fatia uniforme.
- **JEPA-0007-R9** Trecho em quarentena NÃO DEVE entrar. Trecho `unknown` e trajetória imaginada só entram a pedido.
- **JEPA-0007-R10** No modo de pré-treino, o lote DEVE conter só janelas com mídia de origem e DEVE proibir a entrega de latentes.
- **JEPA-0007-R11** Dado um trecho, o banco DEVE listar os lotes de uma tabela que o usaram.
- **JEPA-0007-R12** DEVE dar para ler, ao lado de um trecho, o que se mediu em cada passo dele, com uma só chave. Passo que ninguém mediu DEVE vir como não medido, e nunca como zero.
- **JEPA-0007-R13** Se um trecho sai do replay no meio de um treino, os lotes seguintes DEVEM vir da tabela sem ele, com a chance e o peso dela, e do tamanho pedido.

## Falhas

| Falha | Resposta |
|---|---|
| Nenhuma janela elegível | `JEPA_E_NOT_FOUND`, com o motivo. A tabela conta quantos passos saíram por cada razão |
| Sinal com NaN, infinito ou negativo | `JEPA_E_NON_FINITE`, com a trajetória e o passo |
| A regra pede incerteza e ninguém mandou | As janelas contam como "sem sinal", e o relatório diz quantas. Nada é adivinhado |
| Trecho de outra época | `JEPA_E_SPACE_MISMATCH` |

## Critérios de aceitação

- Em 600 acervos sorteados, janelas e chances batem com um modelo lento escrito direto desta spec (cobre JEPA-0007-R1, JEPA-0007-R2, JEPA-0007-R3 e JEPA-0007-R8).
- O que sai do sorteio segue a chance anunciada, em lotes de 5 (cobre JEPA-0007-R2).
- A soma `q·w·valor` sobre todo o acervo é a média do acervo até a 12ª casa (cobre JEPA-0007-R4).
- Um lote guardado no teste sai igual para sempre (cobre JEPA-0007-R5).
- TV ruidosa com surpresa dez vezes maior leva menos de 2 % da parte de prioridade (cobre JEPA-0007-R6).
- Em 150 acervos sorteados, com buracos, compactação, quarentena, anotações cruzadas e trajetórias apagadas, a tabela tirada do catálogo é idêntica à que o teste monta passo a passo (cobre JEPA-0007-R1, JEPA-0007-R7 e JEPA-0007-R9).
- Os demais requisitos têm um teste cada, com o número no nome.

## Questões em aberto

- **Q1. O produto é a regra certa?** Depende de o treinador saber estimar incerteza. Recomendação: comparar incerteza e ganho no experimento de valor.
- **Q2. Diversidade dentro do lote.** O sorteio por faixas espalha, mas não impede duas janelas que se sobrepõem. Recomendação: medir quanto se repete em dado real antes de complicar.
