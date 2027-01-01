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
