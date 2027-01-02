# Comparação com arquivos: o que saiu

**Para ler vetores já prontos, o arquivo ganha.** Com os dados na memória e passos de 197 kB, o `.npy` mapeado entrega 1.478 janelas por segundo, o Arrow IPC 1.462, e o JEPADB 375. HDF5 e Parquet também passam dele. Ele passa do Lance, o formato do LanceDB, e do WebDataset. Para guardar, o JEPADB é o mais lento de todos.

**Contra o jeito do vídeo, todos os que guardam vetor ganham**, e o JEPADB se paga na segunda passada, sem GPU.

**Na queda do processo, o JEPADB não perdeu nada, e nem o `.npy` nem o Lance.** HDF5 sem `flush`, Parquet e Arrow IPC perderam tudo.

Então: para um conjunto pronto, parado, de um escritor só, use arquivo. O que o arquivo não faz sozinho está em [ao_vivo](../ao_vivo/RESULTADO.md).

O desenho e os limites estão em [PLANO.md](PLANO.md). Foram três rodadas, todas em 2 de janeiro de 2027, em máquinas de 4 núcleos virtuais e só processador. **Compare números só dentro da mesma rodada:** a máquina mudou entre elas.

| Rodada | Banco medido | Máquina | O que tem |
|---|---|---|---|
| [1](resultados/bruto.jsonl) | `b1a8fb1` | Xeon de 2,1 GHz | Tudo do plano |
| [2](resultados/depois.jsonl) | `0adee5c` | Xeon de 2,1 GHz | Só `.npy` e JEPADB, com a leitura e a gravação novas dele |
| [3](resultados/novo.jsonl) | `c92cad8` | Xeon de 2,8 GHz, disco mais lento | Todos os formatos, com Arrow IPC e Lance |

## Todos os formatos, na mesma máquina (rodada 3)

Janelas por segundo: mediana, com a menor e a maior de três. Vetores sorteados, em vez dos do vídeo: ninguém comprime, e o conteúdo não muda a conta.

**Passos grandes: 197 kB cada, 944 MB, janelas de 16**

| Caminho | Guardar, s | Quente, 0 processos | Quente, 2 | Frio, 0 | Frio, 2 |
|---|---|---|---|---|---|
| `.npy` | 0,84 | **1478** (1347 a 1486) | 714 (674 a 761) | **335** (334 a 398) | 387 (324 a 410) |
| Arrow IPC | **0,68** | 1462 (1442 a 1483) | **836** (806 a 878) | 329 (318 a 372) | 413 (408 a 500) |
| HDF5 | 0,73 | 700 (696 a 791) | 606 (579 a 646) | 323 (305 a 331) | **444** (426 a 476) |
| Parquet | 1,09 | 504 (489 a 528) | 495 (476 a 521) | 191 (181 a 206) | 357 (305 a 402) |
| JEPADB | 4,13 | 375 (362 a 402) | 319 (298 a 321) | 338 (332 a 343) | 348 (312 a 366) |
| JEPADB cifrado | 5,04 | 315 (300 a 325) | 279 (270 a 286) | 284 (246 a 288) | 292 (277 a 324) |
| Lance | 1,23 | 218 (217 a 219) | 263 (262 a 279) | 185 (184 a 187) | 268 (254 a 283) |
| WebDataset | 1,72 | 176 (175 a 237) | 251 (249 a 265) | 155 (144 a 155) | 251 (196 a 255) |

Com os dados fora da memória e sem processo a mais, o JEPADB empata com o `.npy`: aí quem segura é o disco.

**Passos pequenos: 4,6 kB cada, 369 MB, janelas de 4**

| Caminho | Guardar, s | Quente, 0 processos | Quente, 2 | Frio, 0 | Frio, 2 |
|---|---|---|---|---|---|
| Arrow IPC | **0,38** | **76498** (76069 a 106771) | **19351** (17873 a 20121) | **12586** (11742 a 13411) | **13069** (10236 a 13954) |
| `.npy` | 0,84 | 50195 (46426 a 64350) | 18106 (17068 a 19096) | 4406 (4275 a 4709) | 6372 (5824 a 7211) |
| JEPADB cifrado | 7,60 | 16054 (15360 a 16628) | 6371 (6007 a 6585) | 9232 (9219 a 10025) | 6346 (5502 a 6442) |
| JEPADB | 9,17 | 12778 (11919 a 13781) | 5325 (5235 a 5813) | 4680 (3315 a 4772) | 4423 (3921 a 4924) |
| Lance | 0,90 | 8892 (8725 a 9232) | 10752 (10331 a 11206) | 6388 (6004 a 6970) | 8829 (8646 a 9323) |
| Parquet | 1,04 | 3272 (2313 a 4147) | 6956 (6005 a 7185) | 1095 (939 a 1178) | 4581 (4481 a 4743) |
| WebDataset | 6,93 | 2067 (1983 a 2105) | 2091 (1914 a 2281) | 1840 (1810 a 1842) | 1608 (1577 a 1799) |
| HDF5 | 0,53 | 1800 (1706 a 1871) | 2727 (2005 a 2892) | 1344 (1237 a 1370) | 1936 (1833 a 1939) |

O JEPADB em claro saiu mais lento que o cifrado, e isso não faz sentido pelo desenho: guardá-lo variou de 7,2 a 16,8 s, sinal de que a máquina oscilou naquela hora. Não repetimos.

**Uma trajetória curta confirmada no disco por vez:** 59 por segundo no JEPADB, 353 no `.npy` com `fsync`.

## O que mudou no JEPADB (rodadas 1 e 2)

| Passos grandes, na memória | Rodada 1 | Rodada 2 |
|---|---|---|
| JEPADB, janelas por segundo | 315 | 590 |
| JEPADB cifrado | 221 | 442 |
| `.npy`, que não mudou | 2.032 | 2.436 |
| JEPADB, trajetórias curtas por segundo, uma de cada vez | 16 | 83 |

O `.npy` subiu 20 % sem ninguém mexer nele: esse tanto é a máquina. O resto é a entrega de lotes nova e a gravação que não espera companhia.

# A primeira rodada, como foi medida

## Passos grandes: 197 kB cada, 944 MB, janelas de 16

Janelas por segundo: mediana, com a menor e a maior de três.

| Caminho | Guardar, s | Disco, MB | Quente, 0 processos | Quente, 2 | Frio, 0 | Frio, 2 |
|---|---|---|---|---|---|---|
| Vídeo, só decodificar | | 4 | 188 (179 a 190) | 275 (262 a 278) | | |
| `.npy` | 0,71 | 944 | **2032** (857 a 2216) | **1144** (1034 a 1152) | **400** (319 a 407) | 564 (501 a 615) |
| HDF5 | 0,63 | 944 | 977 (956 a 1034) | 848 (848 a 872) | 358 (347 a 369) | **633** (599 a 669) |
| WebDataset | 1,28 | 907 | 322 (310 a 336) | 400 (397 a 409) | 174 (168 a 187) | 330 (323 a 369) |
| Parquet | 0,88 | 944 | 620 (594 a 623) | 797 (773 a 817) | 266 (250 a 267) | 459 (377 a 486) |
| JEPADB | 5,62 | 949 | 315 (307 a 340) | 366 (362 a 376) | 304 (299 a 329) | 372 (361 a 403) |
| JEPADB cifrado | 7,87 | 949 | 221 (219 a 222) | 227 (222 a 230) | 195 (191 a 196) | 256 (234 a 274) |

O JEPADB quase não muda do quente para o frio: o que segura não é o disco. São perto de 1 GB por segundo. Falta medir onde o tempo vai: conferência, cópia ou conexão.

## Passos pequenos: 4,6 kB cada, 369 MB, janelas de 4

| Caminho | Guardar, s | Disco, MB | Quente, 0 processos | Quente, 2 | Frio, 0 | Frio, 2 |
|---|---|---|---|---|---|---|
| `.npy` | 0,67 | 372 | **83743** (74690 a 86783) | **25550** (25315 a 27176) | 6240 (6143 a 6532) | **9329** (8289 a 10122) |
| HDF5 | 0,41 | 370 | 3412 (2797 a 3510) | 5506 (5466 a 5719) | 1826 (1811 a 1912) | 3182 (3133 a 3371) |
| WebDataset | 3,35 | 451 | 4672 (3967 a 5547) | 5242 (4950 a 5525) | 4535 (3855 a 5216) | 4757 (4620 a 4905) |
| Parquet | 0,56 | 372 | 7390 (7311 a 7580) | 10456 (10061 a 11388) | 3724 (3584 a 4301) | 7175 (6998 a 7350) |
| JEPADB | 25,03 | 412 | 26622 (25866 a 27265) | 8258 (7933 a 8290) | **10845** (10584 a 11126) | 8296 (7855 a 8942) |
| JEPADB cifrado | 24,70 | 412 | 13360 (12600 a 13529) | 8080 (8041 a 8299) | 8281 (8152 a 8583) | 8783 (7991 a 10404) |

Sem processo a mais, o JEPADB fica em segundo no quente e em primeiro no frio. Com dois processos ele cai, e o `.npy` também: o lote é pequeno, e passá-lo de um processo a outro custa mais do que lê-lo.

## Guardar: por que tanto

O JEPADB confirma cada trajetória no disco antes de começar a próxima. Os arquivos só foram ao disco no fim. Para separar as duas coisas, medimos de novo, com 200 passos pequenos por trajetória. **Isto não estava no plano**:

| | Trajetórias por segundo |
|---|---|
| JEPADB, uma de cada vez | 16 |
| JEPADB, 8 ao mesmo tempo | 70 |
| JEPADB, 32 ao mesmo tempo | 68 |
| `.npy`, com `fsync` em cada arquivo | 415 |

Com a mesma garantia, o arquivo ainda ganha por 6 vezes. Uma de cada vez, o JEPADB passa o tempo esperando: ele junta gravações por até 50 ms antes de ir ao disco. Quem importa um acervo deve gravar várias ao mesmo tempo.

## A conta toda, em segundos, com os passos grandes

Gerar os vetores uma vez (44 s), guardar, e ler. Uma passada são 300 janelas.

| Caminho | Antes de treinar | Cada passada | 1 | 10 | 100 | Empata com o vídeo em |
|---|---|---|---|---|---|---|
| Vídeo | 0 | 44,94 | 45 | 449 | 4494 | |
| `.npy` | 45,2 | 0,15 | 45 | 47 | 60 | 1,01 passada |
| HDF5 | 45,1 | 0,31 | 45 | 48 | 76 | 1,01 |
| WebDataset | 45,7 | 0,93 | 47 | 55 | 139 | 1,04 |
| Parquet | 45,3 | 0,48 | 46 | 50 | 94 | 1,02 |
| JEPADB | 55,6 | 0,95 | 57 | 65 | 151 | 1,26 |
| JEPADB cifrado | 57,9 | 1,36 | 59 | 72 | 194 | 1,33 |

No JEPADB, 5,5 s do "antes de treinar" são a espera até o vigia liberar os passos.

**Com GPU a conta muda.** O *encoder* aqui fez 111 quadros por segundo. Se uma GPU fizer 5.000, que é um número de exemplo e não medido, o JEPADB passa a empatar com o vídeo em 8 passadas, e o `.npy` continua em 1,1.

## Queda: quem grava é morto com `kill -9`

Seis mortes por formato, logo depois da trajetória 60, cinco delas em momento sorteado.

| Caminho | Dadas por gravadas | Lidas certas |
|---|---|---|
| `.npy` | 394 | 394 |
| HDF5, como se usa por padrão | 391 | **0** (o arquivo não abre) |
| HDF5, com `flush` a cada trajetória | 387 | 387 |
| WebDataset | 370 | 369 |
| Parquet | 393 | **0** (falta o fim do arquivo) |
| JEPADB, em claro e cifrado | 360 e 360 | 360 e 360 |
| Arrow IPC, cinco mortes, na rodada 3 | 312 | **0** (falta o fim do arquivo) |
| Lance, cinco mortes, na rodada 3 | 306 | 306 |

É a morte do processo, e não a queda de energia. Nela, o que não teve `fsync` também se perderia, e isso não foi medido.

## Conferido

Em cada caminho que guarda vetor, 96 janelas dos passos grandes e 768 dos pequenos foram comparadas com os vetores de origem: iguais bit a bit.

## O que não deu certo no caminho

- **O Parquet saiu perto de 8 vezes mais lento** na primeira forma, com listas de `float16`. Trocamos antes de medir.
- **Uma fonte curta nunca chega ao treino.** Com 384 dimensões, o vigia do JEPADB só decide com 384 passos da mesma fonte. Vídeos de 100 quadros, um por fonte, ficaram esperando para sempre. Aqui todos entraram pela mesma fonte.
- **A rodada inteira passou do prazo** de 560 s, e o último caminho (JEPADB cifrado, passos pequenos) foi medido logo depois, sozinho, na mesma máquina. Por isso há mais de uma linha `maquina` nas medidas cruas.

## O que não dá para concluir

- Nada sobre GPU, outro disco, rede de verdade, ou acervo maior que a memória.
- Nada sobre filmagem: o vídeo é desenhado, ocupa 4 MB, e decodifica rápido demais. Com filmagem, o jeito do vídeo deve ficar mais caro; não medimos.
- Nada sobre a qualidade do treino: o *encoder* daqui tem pesos sorteados. Isso está em [experimentos/valor](../valor).

## Repetir

Perto de 12 minutos e 3 GB de disco:

```
cargo build --release -p jepa-server
pip install './python[torch]' av h5py webdataset pylance
python experimentos/arquivos/comparar.py rodar --pasta /tmp/comparacao --saida bruto.jsonl
python experimentos/arquivos/comparar.py relatar bruto.jsonl
```
