# SPEC-004 — Codec preditivo e keyframes

## Objetivo
Reduzir bytes explorando previsibilidade temporal, permitindo reconstrução dentro de tolerância declarada. O codec não presume predictor disponível nem reprodução perfeita.

## Semântica
Para patch i no passo t: alvo observado z(t,i); previsão z_hat(t,i) = Predictor(epoch, predictor_version, reconstructed_context, actions, masks); resíduo r(t,i) = z(t,i) - z_hat(t,i). A previsão consome o estado reconstruído, não o estado original inacessível ao decoder.

## Modos
- ABSOLUTE: valor absoluto BF16/F16/F32 conforme dtype.
- RESIDUAL_Q: resíduo quantizado com escala/zero-point.
- PREDICTED: sem payload tensor somente se reconstrução determinística e tolerância verificadas.
- MASKED: ausente/mascarado, sem inferir valor.
- COPY_REFERENCE: referência explícita anterior, se semântica permitir.

Bit patterns são definidos por codec_version, não por esta enumeração lógica.

## Quantização
Declarar algoritmo/versão, bits, escala, zero-point, shape/layout, arredondamento, saturação, erro máximo e erro observado. SQ4 é candidata experimental, não default universal. PQ depende de medição de recall, erro e custo de decode. BF16 não é lossless.

## Keyframes e error budget
Inserir keyframe por intervalo máximo, mudança incompatível de epoch/predictor, scene cut, erro acumulado excedido ou proporção alta de patches ABSOLUTE. Rastrear erro instantâneo, acumulado, quantização e drift contra referência absoluta. Exatidão exige payload sem quantização ou tolerância verificada.

## Reprodutibilidade
ModelBundle referencia hash do predictor e contrato de runtime. Predictor indisponível/incompatível retorna erro explícito ou usa fallback absoluto. Não fingir reconstrução.

## Benchmarks
Comparar BF16, zstd/lz4, SQ4 residual, PQ residual e predição+resíduo/keyframe. Medir ratio, encode/decode, p50/p95/p99, erro L2/cosseno, drift por horizonte e CPU/GPU por domínio.

---

# Detalhamento

**Estado:** só `ABS` implementado, em `jepa-format`. `DELTA_COPY`, `DELTA_PRED` e SQ4 **não começaram**, e não começam sem a decisão do experimento de valor (JEPA-0010-R1). Formato em [SPEC-003](03-modelo-de-dados-e-formato.md).

## O que entra em cada fase

| Codec | Referência usada | Rede neural? | Quando |
|---|---|---|---|
| `ABS` | nenhuma | não | MVP. Toda ingestão grava assim |
| `DELTA_COPY` | mesmo *patch* no passo anterior **reconstruído** | não | Fase 4, na compactação |
| `DELTA_PRED` | previsão da rede a partir de passos **reconstruídos** | sim | Experimental, se o ganho medido pagar |

## Malha fechada: a regra que impede a deriva

Quem decodifica só tem o que foi reconstruído. Se quem codifica prevê a partir do valor verdadeiro, os dois partem de pontos diferentes, e a diferença cresce a cada passo. Por isso o codificador **refaz o trabalho do decodificador** e prevê a partir do próprio resultado:

```text
rec[k] = z[k]                                          keyframe, exato no dtype
para t = k+1, k+2, ...
  para cada patch i:
    ref  = rec[t-1, i]                                 DELTA_COPY
         | predictor(rec[janela], action_in)[i]        DELTA_PRED
    e0   = |z[t,i] - ref| / (|z[t,i]| + 1e-6)
    se e0 <= eps_elide:       nível 00;  rec[t,i] = ref
    senão:
      q  = sq4(z[t,i] - ref);  cand = arredonda_dtype(ref + desfaz(q))
      e1 = |z[t,i] - cand| / (|z[t,i]| + 1e-6)
      se e1 <= eps_residual:  nível 01;  rec[t,i] = cand
      senão:                  nível 10;  rec[t,i] = z[t,i]
```

Toda a conta é em binary32, sem FMA, com arredondamento ao par. O nível `01` só é aceito se o erro **medido** couber; por isso a garantia não depende de suposição sobre os dados:

> **Em qualquer passo, qualquer *patch* tem erro relativo de no máximo `max(eps_elide, eps_residual)`.**

Simulação com dado sintético e 64 passos sem keyframe ([saída](contas/resultado-simulacoes.txt), S1):

| Malha | Pior erro no passo 1 | no 16 | no 64 |
|---|---|---|---|
| Aberta | 0,049 | 0,682 | 1,355 |
| Fechada | 0,049 | 0,046 | 0,050 |

Logo, **keyframe não serve para conter deriva**. Serve para limitar quanto se lê até chegar a um passo, e quanto se perde se um passo corromper.

## SQ4

Por bloco de 64 dimensões: escala `s` em BF16, arredondada para cima a partir de `max|r|/7`; códigos de 4 bits de −7 a 7; sem `zero_point`. Com d = 1.024: 16 escalas × 2 + 512 = **544 bytes**. Com `zero_point` de 1 byte seriam 560.

O erro de cada dimensão é no máximo `s/2`; no vetor, `sqrt(soma_b 64·(s_b/2)²)`, mais o arredondamento final. Na simulação o erro real ficou em até 0,6 desse limite. Se `d` não é múltiplo de 64, o último bloco é menor.

## Previsão por rede: por que fica para depois

Decodificar exige repetir a rede **bit a bit**. O [PyTorch](../REFERENCIAS.md#pytorch-reprodutibilidade) não garante isso entre versões, plataformas, nem entre CPU e GPU, e na compressão por redes uma diferença mínima já [quebra a decodificação](../REFERENCIAS.md#redes-inteiras-para-compressão). Além disso:

- um preditor com atenção precisa do quadro inteiro: some a leitura de só uma região;
- perder o preditor é perder os dados;
- o preditor do treino muda; o do codec precisa ficar congelado.

Se for adotado: preditor e ambiente de execução presos por *hash* (`codec_bundle_id`), `recon_digest` conferido em toda leitura, e cópia `ABS` mantida até o *digest* ser conferido em uma segunda máquina.

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `codec.eps_elide` | 0,05 | Erro aceito sem gravar nada |
| `codec.eps_residual` | 0,10 | Erro aceito no nível `01` |
| `codec.keyframe_interval` | 16 | Passos entre keyframes |
| `codec.scene_cut_fraction` | 0,45 | Fração de nível `10` que promove o passo a keyframe |
| `codec.min_ratio` | 1,3 | Abaixo disso o bloco fica `ABS` |

## Requisitos

- **JEPA-0004-R1** O codificador DEVE prever só a partir do estado reconstruído.
- **JEPA-0004-R2** O erro por *patch* DEVE respeitar o limite acima. O maior erro medido do passo DEVE ser gravado em `err_rel_max`. Em `ABS` ele é zero: o erro se mede contra o `dtype` da época, e não contra o `f32` que o cliente tinha.
- **JEPA-0004-R3** O modo da referência (cópia ou previsão) DEVE ser marcado por *patch*.
- **JEPA-0004-R4** O decodificador DEVE conferir `recon_digest` e recusar o passo se divergir. Vale também para `ABS`.
- **JEPA-0004-R5** A cadeia NÃO DEVE atravessar blocos, nem buraco de captura, nem mudança de época.
- **JEPA-0004-R6** O compactador DEVE decodificar o bloco novo e comparar com o antigo antes de publicar.
- **JEPA-0004-R7** Recomprimir um bloco que já tem perda DEVE usar como alvo o reconstruído, e DEVE somar os erros declarados, `e_total = e_antigo + e_novo + e_antigo·e_novo`. O padrão é não recomprimir.
- **JEPA-0004-R8** Uma época PODE proibir perda; então só `ABS` é aceito.
- **JEPA-0004-R9** No MVP a ingestão DEVE gravar `ABS`.

## Contas: o codec economiza espaço, e não leitura aleatória

Se a mistura for 50 % elidido, 30 % resíduo e 20 % absoluto (hipótese do documento de engenharia, **não medida**), com keyframe a cada 16:

| Medida | Valor |
|---|---|
| Passo intermediário | 146.637 bytes |
| Média por passo, com colunas fixas | 172,5 kB, ou 3,05 vezes menor |
| Máximo possível com esse intervalo (tudo elidido) | 15 vezes |
| Ler **um** passo ao acaso | 3,1 vezes **mais** bytes que sem codec |
| Ler janela de 16 passos ao acaso | 0,50 do bruto |
| Ler janela de 64 passos ao acaso | 0,37 do bruto |

Por isso a camada morna, usada no treino, começa em `ABS`; o codec é para a fria.

## Falhas e recuperação

| Falha | Resposta |
|---|---|
| Passo corrompido no meio do bloco | Perdem-se os passos seguintes do mesmo bloco, no máximo 15 |
| Preditor do codec indisponível | `JEPA_E_PREDICTOR_MISSING`. Não há fallback silencioso |
| *Digest* divergente em outra máquina | `JEPA_E_RECON_MISMATCH`, com o ambiente gravado e o atual |

## Critérios de aceitação

- Propriedade: para trajetórias aleatórias e adversárias, o erro relatado é o real e cabe no limite (cobre JEPA-0004-R1, JEPA-0004-R2 e JEPA-0004-R7).
- Mesmo bloco decodificado em x86-64 e ARM64 dá o mesmo *digest* em `DELTA_COPY` (cobre JEPA-0004-R4).
- Bloco com buraco, troca de época ou intervalo estourado começa com keyframe (cobre JEPA-0004-R5).
- Compactação com erro injetado é abortada e o bloco antigo continua (cobre JEPA-0004-R6).
- Os dois modos aparecem no mapa de bits e são lidos certo (cobre JEPA-0004-R3).
- Época sem perda recusa `DELTA_COPY`; ingestão só produz `ABS` (cobre JEPA-0004-R8 e JEPA-0004-R9).

## Medições

- **M1.** A mistura real de níveis por conjunto de dados, antes de escrever o codec. Dá para medir com um script sobre latentes em arquivo. **Se a razão ficar abaixo de 1,5, não fazer o codec.**
- **M2.** Queda na qualidade do preditor treinado com dado comprimido contra dado `ABS`. É o que decide os limites, e não o erro L2.
- **M3.** SQ4 contra zstd sobre bytes separados, e contra PQ no resíduo.

## Questões em aberto

- **Q1. Erro relativo por *patch* é a medida certa?** Um *patch* de norma pequena vira absoluto com facilidade. Recomendação: começar assim e olhar M2.
