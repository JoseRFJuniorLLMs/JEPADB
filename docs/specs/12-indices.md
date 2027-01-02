# SPEC-012 — Índices vetorial e espaço-temporal

**Estado:** em implementação, na crate `jepa-index-vector`. Só a busca exata.

## Objetivo

Responder "**quando foi que o mundo esteve parecido com agora, o que se fez, e o que aconteceu depois?**", em uma época e um papel, sem misturar espaços.

Exemplo: um braço robótico está com a peça torta na garra. A busca acha três momentos parecidos no acervo. De cada um volta o trecho seguinte, com as ações: em dois o braço girou o punho e a peça assentou; no terceiro ele insistiu e a peça caiu. Quem decide é o planejador, fora do banco.

## Fora do escopo

Índice por *patch* ([A3](../DECISOES.md#ajustes-feitos-nas-análises-de-partida): dezenas de terabytes de RAM por hora), busca entre épocas (fase 6) e escolha da ação.

## O que se indexa

**O vetor de resumo do passo**, que é a média dos *patches* presentes ou o que a fonte mandar. Um passo pode ter mais de um (`scene_count`): o 0 é a cena.

**Um passo a cada `index.step_stride`**, por número do passo. Passos vizinhos são quase iguais, e indexar todos enche a memória do mesmo instante. Com 16, 20 fluxos a 10 passos por segundo dão 1 milhão de vetores em 22 horas; com 1, em 83 minutos. Buraco de captura não entra.

Cada vetor fica no `dtype` da época, como foi gravado: 2 kB com d = 1.024 em 2 bytes, mais 36 bytes de identificação.

## Busca exata

Varre tudo. Para não fazer a conta cara em tudo:

1. **Conta rápida, em `f32`**, de todos os vetores. O erro dela tem teto conhecido: cada soma parcial acumula `d/16` arredondamentos.
2. **Corte com segurança.** Com a distância rápida de `k` vetores, mais o erro, tem-se um limite: ao menos `k` estão até ali. Quem com certeza passa dele sai.
3. **Conta lenta, em `f64`**, dos que sobraram. Ela decide a ordem. Empate: trajetória, passo, vetor.

Quando `f32` não é confiável (vetor perto dos limites da faixa), o vetor vai direto para a conta lenta. O resultado é o mesmo que fazer tudo em `f64`.

**Medido** ([saída](contas/resultado-busca.txt)), cosseno, d = 1.024, `k` = 10, máquina virtual de 4 núcleos, 31 buscas por linha e duas execuções:

| Vetores | Antes, p50 | Agora, p50 | Agora, a pior |
|---|---|---|---|
| 100 mil, `bf16` | 18 ms | 10 ms | 11 ms |
| 1 milhão, `bf16` | 154 e 177 ms | **84 e 79 ms** | 92 ms |
| 1 milhão, `f16` | 149 e 170 ms | 140 e 129 ms | 178 ms |
| 1 milhão, `f32` | 188 e 180 ms | 130 e 125 ms | 179 ms |

O acerto foi de 10 em 10 nas 50 buscas conferidas contra a conta direta. A meta da [SPEC-010](10-testes-e-roadmap.md), 1 milhão em até 100 ms, é cumprida no `bf16`, o formato padrão, com metade dos núcleos da máquina de referência. Em `f16` e `f32`, com 4 núcleos, **não**; em 8 não medimos. No banco inteiro, com o catálogo e o motor, 1 milhão leva 81 ms, e a pior de 60 buscas, 123 ms: a mediana cumpre, a pior ainda não.

A conta é a mesma, e a memória também. Mudou como ela é escrita: uma função para cada tipo, que o compilador junta de quatro em quatro números, e não de dois em dois; o vetor seguinte é pedido à memória antes de ser usado; e a escolha final pula a página em que ninguém serve.

**Tentado e deixado de fora:** uma primeira varredura com 1 byte por número, com o erro de cada vetor guardado, também exata. Levou 133 ms, com 50 % mais memória e metade da velocidade de inserção. Instruções de 256 bits, escolhidas na hora, dariam perto de 66 ms em `bf16` e 71 em `f16`, em um programa à parte; pedem uma dependência nova, e ficam para quando fizerem falta.

### Achados afastados

Em vídeo, os dez mais parecidos costumam ser o mesmo instante dez vezes. `min_gap` exige uma distância mínima, em passos, entre dois achados da mesma trajetória. Fica o mais próximo, e a busca olha mais longe até completar `k`.

## O que veio depois

De um achado, o leitor lê o passo e até `horizon` seguintes. O passo `t+1` traz em `action_in` a ação aplicada em `t`.

O trecho **para** no horizonte, no fim do que o leitor pode ver, ou em um buraco de captura, e diz qual foi. Não pula o buraco: a transição que ninguém viu não é inventada.

**Medido** no banco inteiro, lendo do disco com o cache vazio ([saída](contas/resultado-cifra.txt)), mediana de 30 leituras e de três execuções:

| O que se lê | Em claro | Cifrado |
|---|---|---|
| 16 passos, resumo e ação | 0,20 ms | 0,23 ms |
| 16 passos, com os *patches* (8,9 MB) | 9,4 ms | 17 ms |
| O passo seguinte, com os *patches* | 1,8 ms | 3,0 ms |

Com 1 milhão de vetores, o tempo é quase todo da busca: dez achados com os 16 passos seguintes, em resumo e ação, somam uns 2 ms aos 80 no motor, e uns 3 a 5 pela rede. Quem decide ao vivo deve pedir primeiro isso, e os *patches* só do trecho escolhido.

**Cifrado custa quase o mesmo** para o resumo, porque o começo do bloco e cada passo se abrem sozinhos ([SPEC-003](03-modelo-de-dados-e-formato.md#cifra)). É o caso comum: só fica em claro a fonte que alguém declarou sem pessoas.

**Medido pela rede**, do pedido à última linha lida, com um índice pequeno e o cache do disco vazio, mediana de 30 pedidos. As duas primeiras linhas são a mediana de três execuções ([saída](contas/resultado-cifra.txt)); a última é de uma só, em outra máquina, depois que a [entrega ficou mais rápida](09-api-e-integracao-ml.md#medido):

| Dez achados, e o que veio junto | Em claro | Cifrado |
|---|---|---|
| Só o achado, resumo e ação | 3,1 ms | 3,6 ms |
| E os 16 passos seguintes | 4,9 ms | 5,1 ms |
| O mesmo, com os *patches* (90 MB) | 105 ms | 140 ms |

A varredura se soma a isso: perto de 80 ms em 1 milhão de vetores. Nesta medida o cliente está na mesma máquina; rede de verdade entre eles não foi medida.

É o que aconteceu, não prova de causa.

## Versão do catálogo

Cada vetor guarda o LSN em que entrou e o em que saiu. A busca diz a versão que quer, e vê o que existia nela, mesmo com o índice mais adiantado.

**Pôr em dia** é o primeiro passo de toda busca. O índice lê no log o que entrou e saiu depois da última versão que viu, e busca os resumos novos onde o retrato diz que eles estão: a compactação pode ter trocado os blocos no meio do caminho. Sem nada novo, não lê nada. Quem prefere não esperar recebe `JEPA_E_STALE`, ou uma resposta com aviso, se aceitar.

O índice **não é gravado**. Ao abrir o banco, ele é refeito dos resumos, que ficam no começo de cada bloco e têm checksum próprio: perto de 0,1 ms por bloco, em claro ou cifrado ([medida](contas/resultado-cifra.txt)), ou uns 2 minutos para 1 milhão de blocos, se o ritmo se mantiver. Daí em diante ele só responde daquela versão para a frente: pedir uma anterior dá erro, e não uma lista com falta.

**Bloco que não se consegue ler não para o resto.** Fica anotado, com o motivo, e é tentado de novo na próxima vez. Até lá a busca responde e diz que não está completa.

**Quem pode aparecer** também sai do retrato: trechos com saúde boa, que aconteceram de verdade, e o que mais se quiser filtrar, como a fonte. O trecho que vem depois de um achado usa a mesma lista, e para onde ela acaba.

## Índice aproximado: depois, e com condição

Só começa depois da decisão do experimento de valor (JEPA-0010-R1). Quando começar:

- a busca exata vira a régua, e toda resposta aproximada diz o recall medido;
- filtro que deixa passar poucos vetores volta para a exata, que aí é mais rápida e não erra;
- as lições do HNSW do HeraclitusDB valem: parâmetro lido de arquivo é conferido, vetor apagado ainda serve de ponte, e a poda não recalcula distância ([SPEC-011](11-reaproveitamento-heraclitusdb.md)).

## Recorte no espaço e no tempo

Não precisa de índice no MVP. O catálogo acha o bloco pelo passo, e o *patch* `(x, y)` tem posição calculada dentro do passo ([SPEC-003](03-modelo-de-dados-e-formato.md)).

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `index.step_stride` | 16 | Indexa um passo a cada tantos |
| `index.threads` | núcleos da máquina | Linhas de execução por busca |

## Requisitos

- **JEPA-0012-R1** Cada coleção DEVE ser de uma época e um papel, e a busca DEVE dizer qual. Vetor de outro espaço ou de outra dimensão DEVE dar erro.
- **JEPA-0012-R2** A busca exata DEVE devolver os mesmos `k`, na mesma ordem, que a conta em `f64` sobre todos os vetores.
- **JEPA-0012-R3** A resposta DEVE dizer a versão do catálogo que viu, se está completa, se é exata, de quantos em quantos passos o índice guarda um, e quantos vetores concorreram.
- **JEPA-0012-R4** Índice atrás da versão pedida DEVE dar `JEPA_E_STALE`, salvo se quem pediu aceitar; nesse caso a resposta DEVE avisar.
- **JEPA-0012-R5** Quem busca DEVE dizer o escopo. Trecho em quarentena ou `unknown` só aparece em modo de diagnóstico.
- **JEPA-0012-R6** Busca em uma versão antiga DEVE dar a mesma resposta enquanto o índice avança.
- **JEPA-0012-R7** Reaplicar o log NÃO DEVE duplicar vetor, e um bloco DEVE entrar inteiro ou não entrar.
- **JEPA-0012-R8** Apagar uma trajetória DEVE tirar os vetores dela da memória, em todas as épocas e versões.
- **JEPA-0012-R9** De um achado DEVE dar para ler os passos seguintes, com a ação. O trecho DEVE parar em buraco ou no que o leitor não pode ver, e dizer por quê.
- **JEPA-0012-R10** Bloco que não se consegue ler NÃO DEVE parar a busca nem sumir em silêncio: a resposta DEVE dizer que não está completa, e o índice DEVE dizer quais passos faltam e por quê.
- **JEPA-0012-R11** Versão de que o índice já não tem tudo DEVE dar erro.

## Falhas

| Falha | Resposta |
|---|---|
| Índice perdido ou duvidoso | Refaz dos blocos. Custa tempo, nunca dado |
| Resumo ilegível, com NaN ou de tamanho errado | O bloco não entra, e o erro diz o passo. A busca segue, e avisa |
| Consulta nula, com cosseno | `JEPA_E_INVALID`: vetor nulo não tem direção |

## Critérios de aceitação

- 400 acervos sorteados, nos três `dtype` e nas duas métricas, com empates, filtros, saídas e valores perto dos limites de `f32`: resposta igual à da varredura lenta (cobre JEPA-0012-R2 e JEPA-0012-R6).
- 6.000 vetores que diferem menos que o erro da conta rápida saem na ordem certa (cobre JEPA-0012-R2).
- 200 acervos sorteados no catálogo de verdade, com compactação, quarentena, troca de época, trajetória apagada e bloco ilegível: o índice posto em dia aos poucos responde igual ao refeito de uma vez, e igual à conta do teste, na versão de agora e nas antigas (cobre JEPA-0012-R6, JEPA-0012-R7, JEPA-0012-R8, JEPA-0012-R10 e JEPA-0012-R11).
- Os demais requisitos têm um teste cada, com o número no nome.

## Questões em aberto

- **Q1. A média dos *patches* serve para achar a situação?** Ela some com o detalhe pequeno: a peça na garra pode pesar menos que o fundo. Recomendação: medir com dado real, e comparar com um resumo por região (`scene_count` maior que 1).
- **Q2. 16 passos é o intervalo certo?** Depende de quão rápido a cena muda. Recomendação: medir o quanto se perde em relação a indexar todos.
- **Q3. Cifrar em duas partes?** Resolvida: uma parte para o começo do bloco e **uma por passo** ([SPEC-003](03-modelo-de-dados-e-formato.md#cifra)). Com só duas, o passo seguinte com os *patches* continuaria abrindo o bloco quase todo, e é isso que o sorteio lê. Refazer o índice de um banco cifrado caiu de 6 ms para 0,09 ms por bloco.
