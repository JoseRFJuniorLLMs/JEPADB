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
