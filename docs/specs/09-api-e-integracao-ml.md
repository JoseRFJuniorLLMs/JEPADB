# SPEC-009 — API e integração ML

## Ingestão
Lotes incluem schema version, model bundle/epoch, source/trajectory, step metadata, tensor descriptors/payloads, actions/masks/predictions/residuals opcionais, idempotency key e write concern. Rejeitar dimensão/dtype/epoch inválidos, NaN/Inf conforme policy, máscaras inválidas, referências quebradas e payload acima dos limites.

## Leitura
Retornos incluem payload/handle, epoch, bundle, provenance, codec metadata, reconstruction error, health state e snapshot version. Política de precisão explícita: exact_payload, reconstructed_within(tolerance) ou approximate_allowed(max_error). Nunca esconder quantização.

## Arrow Flight
Transporte, não formato de verdade. Mapear BF16, masks e patch grids explicitamente; usar extension/metadata quando Arrow não tiver tipo nativo. Batches entregam payload/handles, shapes/strides, IDs, ações/máscaras, sample probability, importance weight e flags de qualidade/reconstrução.

## PyTorch/JAX
PyTorch: IterableDataset, map-style quando índice estável, batch sampler para replay, pin_memory/prefetch e seed reproduzível. JAX: batches e device_put sem acoplar motor ao runtime. GPUDirect/zero-copy não são garantidos; dependem do backend/runtime e exigem fallback/benchmark.

## Segurança e compatibilidade
Autenticação/autorização antes de expor rede multiusuário. Embedded pode usar permissões do SO, mas rede não é confiável. Segredos não aparecem em logs. API e formato persistido têm versionamento independente.
