# SPEC-003 — Modelo de dados e formato físico

## Entidades
- **ModelBundle:** hashes de encoder contexto, encoder-alvo/EMA, predictor, preprocessamento e configuração.
- **SpaceEpoch:** identidade imutável do espaço latente: bundle, dimensão, dtype, normalização, patch geometry, métrica, eixos e semântica de ações.
- **Experience:** fonte, contexto de captura e trajetórias.
- **Trajectory:** passos ordenados, ações e metadados.
- **LatentStep:** epoch, bundle, tempo, ação, máscara, patches e resumo opcional.
- **PredictionRecord:** alvo previsto, predictor e horizonte.
- **ResidualRecord:** erro entre alvo e previsão, escala, norma, estatísticas e codec.
- **Shard:** arquivo imutável com range LSN, epoch, trajetórias, checksums, métricas e estado.

## Semântica de tipos
Distinguir F16 de BF16, shape de bytes físicos, ordem de eixos, patch index de coordenada, máscaras de contexto/alvo/padding/ausência, ação observada de planejada, previsão de observação e resíduo assinado de magnitude de surpresa. Arrow Float16 não equivale a BF16: BF16 terá extensão/metadata e codec explícitos.

## Registro canônico
Formato little-endian, framing explícito e independente de ABI. Header mínimo: magic, format_version, record_type, flags, header_len, payload_len, event_id, LSN, epoch_id, model_bundle_id, trajectory_id, step_index, timestamp opcional, codec_id/version e checksums. Nunca persistir struct Rust diretamente nem depender de padding.

## Shard colunar
Colunas de metadados e buffers: step metadata, actions, scene/slot summary, patch descriptors, masks, keyframe blocks, residual blocks, uncertainty e provenance. Offsets/lengths são verificados contra overflow, tamanho do arquivo e limites antes de alocar.

## Integridade e evolução
Checksum rápido para corrupção acidental; hash criptográfico para identidade. Manifest referencia hash, tamanho, codec, epoch e range LSN. Readers rejeitam major incompatível. Campos opcionais têm defaults explícitos. Migração é operação explícita e transacional; sem alteração silenciosa da semântica.

---

# Detalhamento

**Estado:** bloco `ABS` e shard implementados em `jepa-format`. Os codecs com previsão esperam o experimento de valor ([SPEC-010](10-testes-e-roadmap.md)).

## Modelo formal

Uma trajetória tem passos `t = 0, 1, 2, ...`. O passo `t` tem `N` *patches*, cada um com um vetor de `d` números: `z[t,i]`.

- **Ação.** `a[t]` é aplicada no estado `t` e leva a `t+1`. Na linha do passo `t` guardamos `action_in = a[t-1]`, a ação que **chegou** a ele. Assim a linha se basta para decodificar. No passo 0 não há `action_in`.
- **Previsão do modelo.** `p[t,i]`, calculada pelo treinador com um preditor, um horizonte `k` e uma máscara.
- **Resíduo do modelo.** `r[t,i] = z[t,i] - p[t,i]`, sempre no espaço do papel `target` (ou `shared`).
- **Surpresa**, a única definição usada em todas as specs:

```text
surprise(t) = sqrt( soma_i |r[t,i]|^2 / (soma_i |z[t,i]|^2 + 1e-12) )     i: patches previstos e presentes
```

É relativa e sem unidade: 0 é acerto perfeito; 1 é errar tanto quanto prever zero. Ela **só tem sentido junto de** (`model_bundle_id`, `horizon_k`, política de máscara). Agregados de shard ou trajetória são média e percentil 95 **dos passos**.

- **Resíduo do codec** é outra coisa: a diferença para a referência de compressão ([SPEC-004](04-codec-preditivo.md)). Nunca alimenta prioridade de treino.

### Máscara de treino não é ausência

A máscara diz o que o preditor não viu. Ela é sorteada a cada uso, e o *patch* mascarado é justamente o **alvo**: precisa estar guardado. Por isso o nível `MASKED` deste formato significa só **ausente ou inválido na captura** (proposta P6). A máscara usada em uma previsão vai na anotação daquela previsão.

### Tempos

| Campo | Quem dá | Uso |
|---|---|---|
| `step_index` | fonte | Ordem na trajetória |
| `ts_capture_us` | relógio da fonte | Consulta por janela de tempo. Pode repetir ou recuar |
| `ts_hlc` do evento | log | Quando foi gravado |
| LSN | log | Ordem de commit e versão do catálogo |

## Tipos numéricos

| `dtype` | Código | Bytes | Como |
|---|---|---|---|
| `bf16` | 1 | 2 | Os 16 bits altos do binary32, little-endian, arredondado ao par mais próximo |
| `f16` | 2 | 2 | IEEE binary16 |
| `f32` | 3 | 4 | IEEE binary32 |

Com valores próximos de N(0,1), a simulação dá erro relativo de 1,7e-3 em BF16 e 2,1e-4 em binary16: **oito vezes menos com os mesmos 2 bytes**. BF16 ganha em faixa, e não perde nada quando o *encoder* já produz BF16. "Sem perda" vale sempre em relação ao `dtype` da época.

Na entrega por Arrow, `f16` usa `HalfFloat`; `bf16` usa `UInt16` com a extensão `jepadb.bf16`. Nunca `HalfFloat` para BF16.

## Bloco latente (formato 2)

Passos seguidos de uma trajetória, em little-endian. Os campos são lidos e escritos pelos deslocamentos abaixo, nunca por cópia de struct.

**Cabeçalho, 128 bytes, sempre em claro:**

| Desl. | Tipo | Campo | Nota |
|---|---|---|---|
| 0 | `[u8;4]` | magic | `JPB1` |
| 4 | `u16` | format_version | 2. A 1 cifrava o corpo com uma etiqueta só; nunca saiu em versão do banco, e dá `JEPA_E_FORMAT` |
| 6 | `u16` | header_len | 128 |
| 8 | `u64` | trajectory_id | |
| 16 | `u32` | first_step | |
| 20 | `u16` | step_count | 1 a 256. `first_step + step_count` cabe em 32 bits |
| 22 | `u16` | num_patches | 1 a 65.535 |
| 24 | `u32` | latent_dim | 1 a 65.536 |
| 28 | `u32` | space_epoch_id | |
| 32 | `u32` | model_bundle_id | |
| 36 | `u32` | codec_bundle_id | 0 se o codec não usa preditor |
| 40 | `u8` | role | 0 context, 1 target, 2 shared |
| 41 | `u8` | codec_id | 0 `ABS`, 1 `DELTA_COPY`, 2 `DELTA_PRED`. Hoje 1 e 2 dão `JEPA_E_UNSUPPORTED` |
| 42 | `u8` | dtype | tabela acima |
| 43 | `u8` | flags | bit 0 cifrado |
| 44 | `u16` | action_dim | 0 se não há |
| 46 | `u16` | proprio_dim | estado do corpo do robô; 0 se não há |
| 48 | `[u8;16]` | block_id | ULID |
| 64 | `u64` | body_len | como está no arquivo, com as etiquetas da cifra. Bloco inteiro: até 1 GiB |
| 72 | `i64` | min_ts_capture_us | |
| 80 | `i64` | max_ts_capture_us | |
| 88 | `[u8;12]` | nonce | sorteado por bloco; zeros se em claro |
| 100 | `u16` | scene_count | vetores de resumo por passo, ao menos 1; o primeiro é o da cena |
| 102 | `u16` | grid_rows | linhas da grade; as colunas são `num_patches / grid_rows` |
| 104 | `u32` | meta_crc32c | da parte fixa do corpo; zero se cifrado |
| 108 | `[u8;16]` | reservado | zeros, conferido na leitura |
| 124 | `u32` | header_crc32c | dos bytes 0 a 123 |

`grid_rows` deixa o bloco legível sem consultar a época. `meta_crc32c` fecha uma falha do desenho inicial: a tabela de passos, os resumos, as ações e o `proprio` não tinham soma, e quem lê um passo só não confere o BLAKE3 do bloco. Um bit trocado em uma ação passaria sem aviso.

**Corpo**, cada parte começando em múltiplo de 64 a partir do início do corpo:

1. tabela de passos: `step_count` × 64 bytes;
2. resumos: `step_count × scene_count × latent_dim`, no `dtype`;
3. `action_in`: `step_count × action_dim` em `f32`;
4. `proprio`: `step_count × proprio_dim` em `f32`;
5. payload de cada passo.

Os itens 1 a 4, com o enchimento até o primeiro payload, são a **parte fixa**: o que `meta_crc32c` cobre, e o que se lê para saber onde está cada passo. Todo enchimento é zero. Em claro, o corpo acaba no último byte do último payload, sem enchimento; cifrado, na etiqueta da última parte ([Cifra](#cifra)).

**Entrada da tabela de passos, 64 bytes** (o antigo `LatentStepHeader`):

| Desl. | Tipo | Campo | Nota |
|---|---|---|---|
| 0 | `u32` | step_index | |
| 4 | `u32` | keyframe_step | igual a `step_index` em keyframe |
| 8 | `i64` | ts_capture_us | |
| 16 | `u64` | payload_offset | do início do corpo |
| 24 | `u32` | payload_len | |
| 28 | `u16` | flags | bit 0 keyframe; 1 tem ação; 2 o passo anterior foi buraco; 3 tem `proprio`; 4 sem resumo; 5 o resumo veio da fonte. Os outros são zero |
| 30 | `u16` | n_absolute | |
| 32 | `u16` | n_residual | |
| 34 | `u16` | n_elided | |
| 36 | `u16` | n_absent | os quatro somam `num_patches` |
| 38 | `u16` | reservado | zero |
| 40 | `f32` | err_rel_max | maior erro relativo por *patch*, medido ao codificar; zero em `ABS` |
| 44 | `[u8;16]` | recon_digest | identidade do passo reconstruído, abaixo |
| 60 | `u32` | payload_crc32c | |

**`recon_digest`:** os 16 primeiros bytes do BLAKE3 de (mapa de presença ‖ vetores presentes). O mapa tem 1 bit por *patch*, 1 = presente, *patch* `j` no bit `j % 8` do byte `j / 8`. Os vetores vão em ordem do bloco, no `dtype` da época. Não depende de como o passo foi comprimido.

Coluna sem valor leva zeros, e a marca diz que não há valor. Um passo sem nenhum *patch* não tem média: fica com a marca "sem resumo", salvo se a fonte mandar o seu.

Saíram do desenho inicial: `surprise_l2` e `epistemic_var` (chegam depois e mudam com o preditor: são anotação) e `scene_summary_offset` (a posição é calculada).

**Payload de um passo:**

1. níveis: 2 bits por *patch*, `ceil(N/4)` bytes. O *patch* `j` fica no byte `j / 4`, a partir do bit `2·(j % 4)`; o que sobra é zero;
2. modo da referência: 1 bit por *patch*, `ceil(N/8)` bytes; 0 cópia, 1 previsão. Vale para os níveis `00` e `01`;
3. preenchimento até múltiplo de 64;
4. vetores absolutos, só dos *patches* `10`;
5. preenchimento até múltiplo de 64;
6. resíduos SQ4, só dos *patches* `01`.

Sem nenhum *patch* `01`, o payload acaba no item 4. Um passo inteiro (`num_patches × latent_dim`) também tem de caber em 1 GiB, mesmo que os *patches* estejam ausentes: é o que se aloca para devolvê-lo.

| Bits | Nível | Nome em SPEC-004 | Bytes com d = 1.024 |
|---|---|---|---|
| `00` | elidido | `COPY_REFERENCE` ou `PREDICTED` | 0 |
| `01` | resíduo | `RESIDUAL_Q` | 544 |
| `10` | absoluto | `ABSOLUTE` | 2.048 |
| `11` | ausente | `MASKED` | 0 |

*Patches* vão em **ordem de Morton** na grade: os bits de `x` e `y` intercalados, com `x` nos bits pares; em grade que não é potência de dois, ordena-se pelo código e numera-se em sequência. O vetor do *patch* de posição `j` com nível `L` é o de número "quantos `L` há antes de `j`", que se conta direto no mapa de bits.

### Cifra

Com `flags` bit 0, o corpo é cifrado **em partes**, com ChaCha20-Poly1305 e a chave da trajetória:

| Parte | O que tem |
|---|---|
| 0 | a parte fixa: tabela de passos, resumos, ações e `proprio` |
| `i + 1` | o *payload* do passo de posição `i` |

Exemplo: em um bloco de 16 passos e 8,4 MB, quem quer o resumo lê e abre 34 kB, e quem quer o passo 5 abre isso e mais 512 KiB. Com uma etiqueta só para o corpo, os dois abriam os 8,4 MB. [Medido](contas/resultado-cifra.txt) no banco inteiro, antes e depois: 26 ms contra 0,23 ms para resumo e ação de 16 passos, e 15 ms contra 3 ms para um passo com os *patches*.

**No arquivo**, cada parte começa em múltiplo de 64 e ocupa `align64(tamanho + 16)`: o conteúdo, zeros de enchimento, e a etiqueta nos últimos 16 bytes. O enchimento é cifrado junto: no corpo não há byte sem conferência. Isso vale também para o último *payload*. `payload_len` não conta o enchimento nem a etiqueta.

**O autenticado junto com cada parte** são 128 bytes: os bytes 0 a 123 do cabeçalho, e o número da parte em `u32` *little-endian*. O cabeçalho tem o `block_id`, a trajetória, o sorteio do *nonce* e o tamanho. Uma parte não abre no lugar de outra, nem do mesmo bloco, nem de outro com a mesma chave.

**O *nonce* de cada parte** é o do cabeçalho, com o número da parte, em `u16` *little-endian*, em XOR com os dois últimos bytes. São no máximo 257 partes, porque um bloco de mais de 256 passos é recusado ao gravar e ao ler. É o que o [TLS 1.3](../REFERENCIAS.md#nonce-por-registro) faz com o número do registro. Dentro de um bloco nunca se repete. Entre blocos da mesma chave, a chance de repetir **uma vez**, em uma trajetória cheia (2³² passos em uma época e papel), é perto de 2⁻³⁶ com blocos de 16 passos, e 2⁻³² no pior caso, que são blocos de um passo só.

**Quem reescreve** um bloco (recodificação) sorteia outro *nonce*. Quem só muda o bloco de arquivo (compactação) copia os bytes como estão.

As posições dos *payloads* só são usadas depois que a parte 0 abriu. `meta_crc32c` fica zero: a etiqueta já cobre a parte fixa, e a soma em claro revelaria algo dela. O que o cabeçalho diz fica à vista: trajetória, época, tempos, tamanho. Destruir a chave continua apagando tudo.

## Shard (formato 1)

```text
0       cabeçalho de 4.096 bytes
4.096   bloco, bloco, ...   cada um começa em múltiplo de 4.096
fim     só quando selado: rodapé, no múltiplo de 4.096 seguinte, e fecho de 64 bytes
```

| Cabeçalho | Tipo | Campo |
|---|---|---|
| 0 | `[u8;4]` | magic `JPS1` |
| 4 | `u16`, `u16` | versão 1; tamanho, 4.096 |
| 8 | `[u8;16]` | shard_id, ULID |
| 24 | `u32` | space_epoch_id |
| 28 | `u8` | role |
| 32 | `i64` | criado em, µs |
| 4.092 | `u32` | crc32c dos bytes 0 a 4.091 |

| Entrada do rodapé, 128 bytes por bloco | Tipo | Campo |
|---|---|---|
| 0 | `u64`, `u64` | posição; tamanho |
| 16 | `[u8;16]` | block_id |
| 32 | `[u8;32]` | BLAKE3 do bloco |
| 64 | `u64` | trajectory_id |
| 72 | `u32`, `u16`, `u16` | first_step; step_count; passos que são buraco |
| 80 | `i64`, `i64` | tempo mínimo; máximo |
| 96 | `u32` | model_bundle_id |

| Fecho, os últimos 64 bytes do arquivo | Tipo | Campo |
|---|---|---|
| 0 | `[u8;4]` | magic `JPSF` |
| 4 | `u16`, `u16` | versão 1; tamanho, 64 |
| 8 | `u64`, `u64` | posição do rodapé; tamanho |
| 24 | `u32`, `u32` | número de blocos; crc32c do rodapé |
| 32 | `[u8;16]` | shard_id, igual ao do cabeçalho |
| 60 | `u32` | crc32c dos bytes 0 a 59 |

O que não está nas tabelas é reservado: zero, conferido na leitura.

O rodapé permite listar o shard sem o catálogo, para conferência e resgate. Quem **decide** o que existe é o log: um bloco listado aqui e sem evento não existe.

**LSN não está no bloco**, porque o bloco é gravado antes do commit. Ele está no evento que nomeia o bloco.

### A pasta de shards

`jepa-storage` cuida dos arquivos, chamados `<shard_id em 32 dígitos hexadecimais>.jps`. Cada um recebe blocos de **uma** época e papel até `storage.shard_max_bytes`, é selado com o rodapé, e daí em diante não muda.

**Escrever.** Os blocos entram em grupo, e o grupo termina com um `fsync` por shard tocado, mais um da pasta se algum arquivo é novo. Só então saem os endereços que o evento de commit vai nomear. Escrita que falha no meio é desfeita voltando o arquivo ao tamanho **real** anterior. Voltar ao múltiplo de 4.096 seguinte pediria espaço, e é com o disco cheio que mais se desfaz: o simulador mostrou a escrita parando por isso.

**Abrir.** Com o log já reaplicado, cada shard é comparado com os blocos que o log nomeia:

| O que há | O que se faz |
|---|---|
| Selado, com rodapé íntegro | Nada |
| Aberto, ou com o rodapé estragado | Corta o que vem depois do último byte confirmado, escreve o rodapé de novo e sela |
| Bloco confirmado que não cabe no arquivo, ou arquivo que sumiu | **Relata, e não toca no arquivo** |
| Sem nenhum bloco confirmado | Relata como sobra; a coleta apaga |
| Sem espaço para selar | Os blocos se leem normalmente; a próxima abertura tenta de novo |

Exemplo: o shard tem 120.000 bytes, e o último bloco que o log nomeia acaba no byte 90.400. Os 29.600 restantes são de um grupo cuja resposta nunca saiu: são cortados, contados e relatados, sem cópia, porque nenhum evento os nomeia. Se o shard tivesse 80.000 bytes, faltaria dado confirmado: nada é cortado, e o bloco aparece na lista de perdas.

A abertura só confere tamanhos e rodapés. O conteúdo é conferido a cada leitura, e todo de uma vez no `verify`.

**Ler.** Por `pread`, e não por `mmap`. Um trecho de passos lê o começo do bloco e só os *payloads* pedidos. Em bloco cifrado é igual: cada parte se abre sozinha. Bloco íntegro no endereço de outro também é erro.

**Liberar espaço.** A compactação copia os blocos vivos de arquivos quase mortos para um shard novo, só das cópias, sela, e um evento troca os endereços. Quem grava não espera por isso, nem pela hora de apagar o arquivo antigo. O arquivo antigo só é apagado quando nenhum retrato em uso o cita. Um shard que este processo escreveu espera ainda `storage.gc_grace_s` depois de selado, porque o retrato que o cita pode estar por sair.

`Engine::compact(min_dead)` escolhe os arquivos selados em que ao menos essa parte dos bytes de bloco está morta, por trajetória apagada ou trilha aposentada. Com 0,5, cada byte copiado libera ao menos outro. A cópia é byte a byte, com o BLAKE3 conferido antes: bloco cifrado continua com o mesmo *nonce* e a mesma chave, e bloco ilegível fica onde está, segura o arquivo dele e é relatado. A ordem é a de toda escrita, arquivo primeiro e evento depois, com um `fsync` a cada 8 MiB de cópias, porque quem grava divide o disco com elas. Uma queda no meio deixa o bloco no endereço antigo. É preciso ter espaço para as cópias antes de liberar o dos arquivos velhos; se não houver, a cópia sai do disco na hora, e a gravação continua. O servidor chama a compactação sozinho ([SPEC-008](08-durabilidade-e-recuperacao.md#apagar-uma-trajetória)).

## Anotação

Ligada a blocos já confirmados: surpresa, incerteza e ganho de aprendizado por passo (`f32` cada), a máscara usada, e opcionalmente a surpresa por *patch*. Chave: (bloco, `model_bundle_id`, `horizon_k`, política de máscara, revisão). O tensor do resíduo **não** é guardado no MVP: ele se recalcula.

**Não há arquivo de anotação.** Os valores são pequenos e ficam no próprio evento do log; o catálogo guarda só o LSN. Um arquivo por bloco seriam milhões de arquivos de poucas centenas de bytes.

## Requisitos

- **JEPA-0003-R1** Todo número persistido DEVE ser little-endian e lido por deslocamento.
- **JEPA-0003-R2** O leitor DEVE conferir limites, somas e campos reservados **antes** de alocar memória ou usar um tamanho lido.
- **JEPA-0003-R3** Versão maior desconhecida DEVE dar `JEPA_E_FORMAT`. Não se adivinha.
- **JEPA-0003-R4** O bloco NÃO DEVE depender de outro bloco para ser lido: o primeiro passo é sempre keyframe.
- **JEPA-0003-R5** O *hash* do bloco é o BLAKE3 do cabeçalho mais o corpo **como gravados**, e DEVE constar do evento de commit.
- **JEPA-0003-R6** BF16 DEVE ser sempre rotulado como tal. NÃO DEVE sair como binary16.
- **JEPA-0003-R7** Vetor com NaN ou infinito DEVE ser recusado, ou gravado como ausente se a fonte pedir; nunca guardado como número.
- **JEPA-0003-R8** Trajetória imaginada DEVE ser marcada na abertura e ficar fora do replay por padrão.
- **JEPA-0003-R9** Vetor de resumo DEVE ser a média dos *patches* presentes, salvo se a fonte enviar o seu e disser qual método usou. A média se soma em binary64, em ordem do bloco, sobre os vetores **como gravados**: quem tem o bloco refaz a conta e chega aos mesmos bits.
- **JEPA-0003-R10** Ler um trecho DEVE ler do disco só o começo do bloco e os *payloads* dos passos pedidos, e DEVE conferir cada parte lida.
- **JEPA-0003-R11** A coleta NÃO DEVE apagar shard citado por um retrato em uso, nem shard que ainda recebe blocos.
- **JEPA-0003-R12** Uma parte cifrada NÃO DEVE abrir no lugar de outra, do mesmo bloco ou de outro com a mesma chave. Dentro de um bloco, nenhum *nonce* PODE se repetir.
- **JEPA-0003-R13** Compactar e apagar arquivos NÃO DEVEM fazer quem grava, apaga ou lê esperar por uma cópia ou por um arquivo que sai.

## Invariantes

- **I1.** `n_absolute + n_residual + n_elided + n_absent = num_patches`, e batem com o mapa de bits.
- **I2.** Keyframe não tem nível `00` nem `01`.
- **I3.** Os passos de um bloco são contínuos: `step_index = first_step + posição`.

## Falhas e recuperação

| Falha | Erro | Efeito |
|---|---|---|
| CRC do cabeçalho ou da parte fixa errado | `JEPA_E_CORRUPT` | Bloco indisponível; segmento marcado |
| CRC de um passo errado | `JEPA_E_CORRUPT` | Passos anteriores do bloco ainda servem; os seguintes que dependem dele, não |
| `recon_digest` diferente | `JEPA_E_RECON_MISMATCH` | Não devolve o passo |
| Rodapé ausente em shard aberto | nenhum | Normal; usa o log |
| Rodapé estragado | nenhum | Refeito do log na abertura |
| Arquivo cortado ou sumido | `JEPA_E_CORRUPT` | O banco abre; os blocos que faltam são relatados |

## Parâmetros

Os valores são escolha inicial, e não medida.

| Nome | Inicial | Para quê |
|---|---|---|
| `storage.shard_max_bytes` | 1 GiB | Daqui em diante o shard é selado. Maior custa mais para liberar espaço; menor enche a pasta |
| `storage.max_open_files` | 256 | Arquivos que a leitura mantém abertos |
| `storage.gc_grace_s` | 600 | Espera de um shard recém-escrito antes de poder ser apagado |

## Contas

Com 256 *patches*, d = 1.024 e 2 bytes: 524.288 bytes por passo; 18,87 GB por hora e por fluxo; 2,05 TB por bilhão de *patches*. Cabeçalhos e colunas fixas somam cerca de 2,3 kB por passo, ou 0,4 %. Mais em [dimensionamento](contas/resultado-dimensionamento.txt).

Medido uma vez, em uma máquina virtual de 4 núcleos: 722 MB/s gravando com um `fsync` por bloco, onde o disco sozinho dava 1,0 GB/s, e mediana de 0,74 ms para ler um passo de 512 KiB que não estava na memória. Comando e números em [resultado](contas/resultado-storage.txt).

## Critérios de aceitação

- Ida e volta com propriedades aleatórias em todas as combinações de `dtype`, codec, grade e dimensão (cobre JEPA-0003-R1, JEPA-0003-R4 e JEPA-0003-R9).
- *Fuzzing* de cabeçalho, tabela e rodapé por 24 horas, sem pânico nem alocação acima do tamanho do arquivo (cobre JEPA-0003-R2 e JEPA-0003-R3).
- Trocar qualquer bit de um bloco é detectado (cobre JEPA-0003-R5).
- Um bloco de exemplo de cada tipo e um cifrado, guardados no repositório, são lidos igual por Rust e por um leitor Python independente (cobre JEPA-0003-R1 e JEPA-0003-R6).
- NaN na entrada e trajetória imaginada seguem a regra (cobre JEPA-0003-R7 e JEPA-0003-R8).
- Todo trecho de todo bloco é igual ao do bloco inteiro, e os bytes lidos do disco são contados (cobre JEPA-0003-R10).
- Compactar e coletar com um retrato antigo ainda em uso: ele lê os mesmos bytes (cobre JEPA-0003-R11).
- Cada parte no lugar de cada outra, também entre blocos de mesmo sorteio, e o maior bloco com 257 *nonces* diferentes (cobre JEPA-0003-R12).
- Com a compactação parada no meio, ao criar o arquivo das cópias e ao apagar um antigo, gravar, apagar e ler terminam (cobre JEPA-0003-R13).

## Questões em aberto

- **Q1. Lance ou Parquet em vez de formato próprio?** O bloco é unidade de commit, de cifra e de leitura ao mesmo tempo, e o [Lance](../REFERENCIAS.md#lance) tem manifesto próprio, que seria um segundo lugar decidindo o que existe. Recomendação: formato próprio por dentro, exportação para Parquet e Lance por fora.
- **Q2. Guardar contexto e alvo?** Com EMA são dois vetores por *patch*, e o dobro do espaço. Recomendação: em época congelada, guardar só `shared` ou `target`.
