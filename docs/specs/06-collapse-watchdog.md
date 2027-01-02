# SPEC-006 — Collapse Watchdog e quarentena

## Objetivo
Detectar sinais de colapso total/dimensional e impedir que shards suspeitos alimentem replay padrão. Não certifica qualidade semântica do modelo.

## Métricas por epoch/fonte/shard/janela
Welford para média/variância marginal, percentis de desvio padrão, normas, duplicatas/quase duplicatas, estimativa de posto efetivo, correlação amostrada/sketch de covariância, distribuição de surprise/residual e divergência contexto-alvo.

## Complexidade
Welford marginal é O(d) por vetor, mas não detecta todos os colapsos dimensionais. Sketching tem custo e erro próprios e precisa ser validado com colapsos sintéticos. Não declarar overhead fixo sem benchmark.

## Baselines
Thresholds são versionados por epoch/fonte, com warm-up, amostra mínima e robustez a outliers. Não usar limiar global 0,25 sem considerar escala, normalização e domínio.

Estados: healthy, suspect, quarantined, recovering, retired. Toda transição registra motivo, métricas, janela, algoritmo e ator.

## Política
Suspect sinaliza e pode limitar elegibilidade; quarantined não entra no replay padrão, mas permanece disponível em modo diagnóstico; recovering exige janela validada; healthy é elegível; retired não recebe novas escritas. Nunca apagar dados automaticamente.

Decisão retorna status, score, métricas, baseline, janela, confiança, reason codes e watchdog_version. Override é auditado e não apaga decisão original.

---

# Detalhamento

**Estado:** implementado, em `jepa-ingest` (módulo `watchdog`: janelas, medidas e regras) e `jepa-catalog` (módulo `health`: estados e decisões). Testado com dado inventado; **nenhum limite foi ajustado com dado real**.

> **Proposta P7.** A saúde é por **segmento**: trecho contínuo de passos de uma trajetória, em uma época e papel, com um só estado de saúde. Um shard mistura muitas fontes, e uma câmera parada não pode tirar as outras do treino. Uma decisão sobre parte de um segmento o divide.

## O que cada medida enxerga

Simulação com vetores sintéticos de 1.024 dimensões, 8.192 amostras ([saída](contas/resultado-simulacoes.txt), S3):

| Caso | p5 do desvio | Correlação² média | Posto efetivo | Posto por esboço de 32 |
|---|---|---|---|---|
| Saudável | 0,99 | 0,0001 | 1.008 | 31,9 |
| **Posto 12, girado** | **0,64** | 0,083 | 12,0 | 11,3 |
| Posto 128, girado | 0,91 | 0,007 | 127,9 | **30,9** |
| **Cena parada, *encoder* bom** | **0,05** | 0,0001 | 1.008 | 31,9 |
| Ruído puro, sem informação | 0,99 | 0,0001 | 1.008 | 31,9 |

- **Variância por dimensão** perde o colapso de posto 12 (passa do piso de 0,25) e acusa a cena parada, que é normal.
- **Esboço de posto 32** não distingue 128 de 1.008: ele não consegue ver acima de 32.
- **Correlação de 512 pares** olha 0,1 % dos 523.776 pares. A média sai razoável quando a redundância é espalhada, e varia de 0,0001 a 0,0118 quando 64 dimensões são cópias umas das outras. E muda com a base: a mesma nuvem deu 0,0001 nos eixos e 0,21 girada.
- **Posto efetivo** não muda com a base e separa os casos.
- **Nenhuma** percebe ruído puro. Posto alto é necessário, não suficiente ([RankMe](../REFERENCIAS.md#rankme)). Saúde estatística não é qualidade.

## Duas perguntas separadas

| Pergunta | Onde se mede | Ação |
|---|---|---|
| **O *encoder* colapsou?** | No conjunto fixo de referência da época, ao registrá-la; e na janela global de muitas fontes | Época não vira `active`; alarme |
| **Esta fonte está estranha?** | Janela por fonte, contra a linha de base **dela** | Segmento `suspect` ou `quarantined` |

Assim a câmera parada aparece como fonte sem novidade, e não como colapso.

A janela global junta a última janela de cada fonte, em partes iguais, e só fala do *encoder* quando:

- há **pelo menos duas** fontes: em uma só, saída constante e cena parada são a mesma coisa;
- para acusar posto baixo, **mais da metade** das fontes também caiu em relação a si mesma. O colapso atinge quase todas de uma vez. Se cada uma está como sempre esteve, o posto baixo é do que elas mostram.

Consequência: em um banco de uma câmera só, o colapso chega a `suspect` e não a `quarantined`.

## Onde roda

O vigia **puxa**. Ele procura no catálogo os segmentos `unknown` e `recovering`, lê os blocos já confirmados, mede, e grava a decisão como mais um evento. A escrita não sabe que ele existe. Se ele parar ou travar, ela segue; se o processo cair, os segmentos continuam `unknown` no disco, e ele recomeça dali.

O preço: um passo novo só fica elegível para o replay quando a janela dele fecha. Com os valores iniciais são 2.048 passos por fonte, perto de 3,5 minutos a 10 passos por segundo. Aumentar `watchdog.patches_per_step` encurta, e piora a amostra (Q2).

## Cálculo

Por janela, que é de uma fonte e pode juntar muitas trajetórias curtas dela:

1. **Todo vetor, O(d):** soma e soma dos quadrados, descontado o primeiro vetor para não perder casas; norma; não finitos, que a entrada já contou; quanto os *patches* de um passo diferem entre si; e se o passo repete o anterior.
2. **Amostra:** até 4 *patches* sorteados por passo, com semente tirada do próprio trecho: avaliar de novo dá a mesma amostra. Passo que repete o anterior não entra.
3. **No fechamento:** covariância exata da amostra e autovalores.

"Repete o anterior" é mudança menor que 10 % da variedade **dentro do passo**. A norma não serve de régua: em vetores longe do zero, qualquer mudança é pequena perto dela, e toda cena pareceria parada.

A janela fecha quando a amostra enche; ou com 4 vezes os passos que a encheriam, se quase nada muda; ou logo, se os *patches* de cada passo são quase iguais entre si, porque aí esperar novidade não adianta. Se a fonte para, a sobra é avaliada depois de `watchdog.idle_ms`: sozinha, se dá o mínimo de vetores, ou como trecho curto.

```text
posto_efetivo = exp( - soma_k p_k ln p_k ),   p_k = s_k / soma s    s_k = raiz dos autovalores da covariância
```

Diferenças para o RankMe, que não devem ser esquecidas: centralizamos os dados, e medimos a saída do *encoder*. Por isso só se compara com a linha de base da mesma época, nunca com números de artigo. Com `n` amostras o posto não passa de `n-1`: a amostra precisa ser bem maior que `d`.

**Medido** ([saída e comando](contas/resultado-entrada.txt)): 0,71 ms por passo de 256 vetores de 1.024, e 2,5 s por janela para o posto. Uma câmera a 10 passos por segundo custa perto de 2 % de um núcleo de 2,1 GHz; cem câmeras pedem dois núcleos.

## Trechos curtos

Um vídeo de dez segundos em cada fonte, ou o fim de uma gravação longa: a fonte parou, e não dará nunca os 4 × d vetores que o posto pede. Na primeira versão esses passos ficavam `unknown` para sempre, e o fim das gravações era medido junto com os passos bons de antes.

**Isso escondia o colapso.** Com 64 dimensões e o *encoder* estragado (posto 4) nos últimos 12 passos, a mistura com a janela anterior tem posto de bom. Por isso a regra é: **o que chega nunca se mistura com o que já foi aprovado.** O que é curto demais junta-se só a outros trechos que também esperam, da mesma época e papel, e é julgado por uma destas comparações:

1. **Contra outros tantos vetores bons**, quando o espaço já tem trecho `healthy`. Cada trecho curto ganha três pares: os mesmos passos seguidos, da própria fonte se ela tem passado, ou de outras. Dos dois lados usa-se a mesma quantidade de vetores, e vale o par do meio. O posto de poucos vetores é baixo até em um *encoder* bom, e assim o desconto é igual nos dois lados.
2. **Contra a linha de base da época**, quando nada ainda foi aprovado. Aí as curtas esperam somar 4 × d vetores.

Norma, não finitos, saída constante e cena parada são de cada trecho. Quem falha nisso sai antes, e não estraga a mistura dos outros.

Não há segunda janela para confirmar, então o que pediria quarentena "em duas janelas seguidas" a dá já na primeira. **Na dúvida, o trecho curto fica fora do treino**: uma pessoa o devolve com uma ordem, e um modelo que já treinou com lixo não desaprende.

Poucos vetores também não provam que o *encoder* está bom: `n` vetores não mostram um colapso de posto perto de `n`, nem mais alto. Então:

- com menos de **d** vetores, o que passa é `suspect`, com o motivo `few_distinct`. Entra no treino com a marca;
- quando os marcados e os novos somam d vetores, são julgados de novo, todos juntos: ficam `healthy`, ou saem todos;
- depois de uma saída dessas, os próximos curtos nem com a marca passam, e esperam somar d. Uma janela inteira aprovada no mesmo espaço desfaz a desconfiança;
- com menos de `watchdog.short_vectors`, até um colapso grave parece meio colapso, e o que seria `suspect` por posto baixo vai para a quarentena.

**Medido** com dado inventado (`cargo test --release -p jepa-ingest --test curtas -- --ignored --nocapture`). Um vídeo só, com 64 dimensões e 4 vetores por passo, em um banco que já tem dado bom, 100 sorteios por casa. Quantos **entraram** no treino, todos com a marca:

| Passos | *Encoder* bom | Posto 16 | Posto 8 | Posto 4 | Posto 2 | Posto 1 |
|---|---|---|---|---|---|---|
| 1 | 100 | 100 | 100 | 100 | 0 | 0 |
| 2 | 100 | 100 | 99 | 0 | 0 | 0 |
| 3 | 100 | 100 | 27 | 0 | 0 | 0 |
| 5 | 100 | 100 | 0 | 0 | 0 | 0 |
| 7 | 100 | 0 | 0 | 0 | 0 | 0 |
| 8 e 12 | 100 | 100 | 0 | 0 | 0 | 0 |

Com 384 dimensões e vídeos de 10 passos (40 vetores cada):

| *Encoder* | 120 vídeos, em banco vazio | Um vídeo, em banco com dado bom | Mais vinte, logo depois |
|---|---|---|---|
| Bom | todos no treino | entra com a marca | os 21 no treino, sem marca |
| Posto 4 | nenhum: 101 em quarentena, 19 esperam | não entra | nenhum |
| Posto 12 | nenhum | não entra | nenhum |
| Postos 32 e 64 | nenhum | entra com a marca | nenhum, e o primeiro sai |
| Posto 128 | nenhum | entra com a marca | os 21 com a marca de posto baixo |

O limite que fica: um vídeo só, com colapso de posto 32 em 384 dimensões, entra com a marca. São no máximo d vetores assim por espaço, perto de 96 passos com 384 dimensões, até os marcados somarem o bastante e saírem. Os lotes que os usaram ficam localizáveis (JEPA-0006-R9).

**O que ainda espera, e como se sabe.** O `status` do servidor lista as fontes que esperam, com o motivo, os passos, quantos vetores diferentes eles deram e quantos passos faltam:

| `reason` | O que falta |
|---|---|
| `arriving` | A janela não encheu, e a fonte ainda grava |
| `short` | Passos que mudem de um para o outro, **de qualquer fonte** da mesma época. Passo quase igual ao anterior não conta |
| `recovering` | Uma pessoa devolveu ao vigia um trecho curto demais para medir: só ela decide |
| `no_baseline` | A época foi aprovada sem conjunto de referência |
| `unreadable` | A chave, ou um programa que conheça a versão do bloco |

## Estados

```mermaid
stateDiagram-v2
    [*] --> unknown
    unknown --> healthy
    unknown --> suspect
    unknown --> quarantined
    healthy --> suspect
    suspect --> healthy
    suspect --> quarantined
    healthy --> quarantined
    quarantined --> recovering: revisão ou nova regra
    recovering --> healthy
    recovering --> quarantined
    healthy --> retired
```

Acrescentamos `unknown` aos cinco estados do texto inicial: dado recém-chegado ainda não foi avaliado, e chamá-lo de saudável seria mentira. Por padrão `unknown` **não** entra no replay. Quem treina ao vivo pode pedir que entre (`include_unjudged`, [SPEC-007](07-active-replay-e-consultas.md#treinar-ao-vivo)). De `unknown` se vai direto para `quarantined`: o trecho com muitos NaN, ou a segunda janela de um colapso, não precisa passar por um estado que o deixaria ser sorteado.

`healthy` e `suspect` são elegíveis; `suspect` vai com a marca. Depois que uma **pessoa** decide, o vigia não mexe mais naqueles passos, a não ser que ela os devolva com `recovering`. Trecho em `recovering` curto demais para medir espera uma pessoa.

A mudança de estado é um evento novo no log. O dado não é tocado.

## Regras iniciais

| Sinal | Motivo gravado | `suspect` | `quarantined` |
|---|---|---|---|
| Não finito | `non_finite` | qualquer um | acima de 0,1 % dos vetores |
| Posto efetivo da fonte, em relação à linha de base dela | `low_rank` | abaixo de 0,70 | nunca |
| O mesmo, enquanto ela não tem linha de base: em relação à da época | `low_rank` | abaixo de 0,40 | nunca |
| Posto efetivo na janela global, em relação à linha de base da época | `low_rank` | abaixo de 0,70 | abaixo de 0,40 em duas janelas seguidas |
| Posto efetivo de trechos curtos juntos, em relação a outros tantos vetores bons, ou à linha de base da época | `low_rank` | abaixo de 0,70 | abaixo de 0,40, já na primeira vez; abaixo de 0,70 se são menos de `watchdog.short_vectors` |
| Variação entre todas as fontes, ou dentro do passo, em relação à da época | `constant_output` | abaixo de 0,05 | a global, em duas janelas seguidas |
| p5 do desvio, em relação à linha de base da fonte | `low_spread` | abaixo de 0,50 | nunca |
| Norma média, em relação à linha de base | `norm_shift` | fora de 4 desvios | fora de 8 desvios, em duas janelas |
| Passos quase repetidos | `still_scene` | acima de 95 % | nunca: é cena parada |
| Poucos vetores diferentes para medir o posto; trechos curtos que juntos dão menos de d vetores | `few_distinct` | sempre | nunca |
| Bloco que não passa na conferência de leitura | `unreadable` | | sempre, só o trecho dele |
| Bloco sem chave, ou de versão desconhecida | | nunca | nunca: fica `unknown`, e o `status` diz |

"Em duas janelas seguidas" põe **as duas** em quarentena. A primeira linha de base da época vem do conjunto de referência; a de cada fonte, da média das suas 4 primeiras janelas saudáveis. O desvio da norma nunca conta como menor que 2 % da norma: em época normalizada ele é quase zero, e arredondamento viraria alarme.

| Parâmetro | Inicial |
|---|---|
| `watchdog.window_vectors` | 8.192, e nunca menos que o mínimo para medir |
| `watchdog.min_samples` | 4 × d |
| `watchdog.patches_per_step` | 4 |
| `watchdog.max_stretch` | 4 |
| `watchdog.repeat_tolerance` | 0,10 |
| `watchdog.baseline_windows` | 4 |
| `watchdog.reference_rank` | 0,05 × d: abaixo, a época não vira `active` |
| `watchdog.idle_ms` | 5.000 |
| `watchdog.short_vectors` | 32 |
| `watchdog.still` | 0,95 dos passos repetidos |
| `watchdog.non_finite_quarantine` | 0,001 dos vetores |
| `watchdog.rank_suspect` | 0,70 da linha de base |
| `watchdog.rank_quarantine` | 0,40 da linha de base |
| `watchdog.spread_suspect` | 0,50 da linha de base |
| `watchdog.norm_suspect` | 4 desvios |
| `watchdog.norm_quarantine` | 8 desvios |
| `watchdog.norm_floor` | 0,02 da norma |
| `watchdog.constant` | 0,05 da linha de base |

Estes valores, que são os da tabela de cima, são hipóteses, a ajustar com um modelo de verdade: a taxa de alarme falso e o atraso em acusar um colapso dizem para que lado. Mudou uma regra, sobe a versão do vigia, que vai em toda decisão.

## Requisitos

- **JEPA-0006-R1** O vigia DEVE usar posto efetivo sobre amostra, além da variância por dimensão.
- **JEPA-0006-R2** Variância baixa sozinha NÃO DEVE causar quarentena.
- **JEPA-0006-R3** Época nova DEVE passar pelo conjunto de referência antes de ficar `active`.
- **JEPA-0006-R4** Toda decisão DEVE gravar medidas, linha de base, versão do vigia, janela e motivo.
- **JEPA-0006-R5** Segmento `quarantined` ou `unknown` NÃO DEVE entrar em replay nem em índice padrão, e DEVE poder ser lido em modo diagnóstico. A única exceção é o `unknown` no replay de quem pede `include_unjudged`.
- **JEPA-0006-R6** O vigia NÃO DEVE atrasar a confirmação da escrita, nem apagar dado.
- **JEPA-0006-R7** Mudança manual DEVE registrar quem e por quê, sem apagar a decisão anterior.
- **JEPA-0006-R8** Com menos de `watchdog.min_samples` (inicial: 4 × d) vetores, o posto NÃO DEVE ser comparado com a linha de base, e sem outra comparação o resultado DEVE ser `unknown`.
- **JEPA-0006-R9** Mudança de saúde depois de um sorteio DEVE valer para os próximos lotes; os lotes já entregues DEVEM ser localizáveis, também se o trecho saiu do banco depois.
- **JEPA-0006-R10** O vigia NÃO DEVE mudar o que uma pessoa decidiu, a menos que ela devolva o trecho a ele.
- **JEPA-0006-R11** Fonte que para com menos que o mínimo DEVE ser avaliada com as outras curtas da mesma época. O trecho curto NÃO DEVE ser medido junto com dado já aprovado, e enquanto espera o `status` DEVE dizer qual fonte é, por quê, e quanto falta.
- **JEPA-0006-R12** Bloco que não se lê por falta de chave, ou por ser de versão desconhecida, NÃO DEVE ir para a quarentena.

## Falhas e recuperação

- Vigia parado: a escrita segue, e os segmentos ficam `unknown`. O atraso aparece em métrica.
- Linha de base errada: uma pessoa registra outra e pede a reavaliação da fonte. As decisões antigas ficam.
- Queda entre duas janelas: o que estava na memória se perde, e só atrasa. A segunda janela seguida de um colapso vira a primeira, e a linha de base de uma fonte nova recomeça a contar.
- Bloco que não confere: o trecho dele vai para a quarentena, e o resto da fonte é avaliado.
- Chave perdida, ou bloco de versão mais nova que o programa: o dado pode estar perfeito. O trecho fica `unknown`, o `status` diz, e o vigia tenta de novo quando o banco reabre.
- Reabrir o banco esquece a desconfiança dos trechos curtos: até d vetores podem passar de novo com a marca.
- Disco que falha ao ler uma fonte: ela fica para a ronda seguinte, e as outras são avaliadas.

## Critérios de aceitação

Com teste, em `crates/jepa-ingest/tests/vigia.rs`, `curtas.rs` e `banco.rs`:

- Banco de casos sintéticos, cada um com a resposta esperada escrita antes (cobre JEPA-0006-R1, JEPA-0006-R2 e JEPA-0006-R8). Com d = 64, cinco câmeras, e o defeito começando no meio:

  | Caso | Resposta |
  |---|---|
  | *Encoder* bom | nada é acusado |
  | Saída constante; postos 1, 2, 8 e 16 girados, com a norma mantida | `quarantined`, e o que veio antes fica |
  | Posto 32; metade das dimensões copiada | `suspect` |
  | 1/16 das dimensões copiada | passa |
  | Uma câmera parada, e depois todas | `suspect` por `still_scene`, nunca quarentena |
  | Uma câmera com 1 % dos vetores cinquenta vezes maiores | só ela em quarentena |
  | Ruído puro | **passa**: posto alto não é qualidade, e o teste registra o limite |

- *Encoder* com uma camada zerada não vira época `active` (cobre JEPA-0006-R3).
- Com o vigia travado em uma leitura, as câmeras continuam gravando (cobre JEPA-0006-R6).
- O histórico de um segmento mostra todas as decisões, e dá a lista de lotes que o usaram (cobre JEPA-0006-R4, JEPA-0006-R7, JEPA-0006-R9 e JEPA-0006-R10).
- Dez milhões de janelas sorteadas de um catálogo com trechos indo para a quarentena no meio do treino: nenhuma toca um deles (cobre JEPA-0006-R5 e JEPA-0006-R9). Está em `crates/jepa-replay/tests/catalogo.rs`, e o mesmo pelo servidor em `crates/jepa-server/tests/banco.rs`.
- Do passo à decisão no banco de verdade, com cifra, e a decisão volta ao reabrir (cobre JEPA-0006-R5).

Em 432 mundos inventados, 3,3 milhões de passos sem defeito, nenhum foi acusado ([saída](contas/resultado-entrada.txt)). É mundo gaussiano: não diz a taxa de alarme falso com câmera de verdade.

**Falta:** ajustar os limites com dado real.

## Questões em aberto

- **Q1. Usar o SIGReg do [LeJEPA](../REFERENCIAS.md#lejepa) como sinal?** Ele mede a distância para uma gaussiana isotrópica, e só faz sentido em modelo treinado para isso. Recomendação: opcional por época, depois do MVP.
- **Q2. Vetores do mesmo quadro são parecidos entre si**, e reduzem a amostra efetiva. Recomendação: no máximo 4 *patches* por passo, e medir.
