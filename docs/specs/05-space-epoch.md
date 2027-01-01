# SPEC-005 — Space Epoch e compatibilidade geométrica

## Identidade
Epoch identifica espaço de representação, não versão de arquivo. Inclui hashes de encoder contexto/alvo, predictor, preprocessamento, dimensão, dtype, normalização, patch geometry, métrica e semântica de ações.

## Regras
- Nunca comparar epochs diferentes sem compatibilidade explícita.
- Cada índice pertence a um epoch.
- Shard é imutável e pertence a um epoch.
- Novo checkpoint pode manter epoch se contrato geométrico for idêntico.
- Mudança de dimensão, normalização, tokenização, patch geometry ou semântica cria epoch novo.
- Mudança de predictor pode invalidar codec mesmo quando geometria do embedding é compatível.

## Adapter cross-epoch
Adapter versionado registra hashes dos conjuntos âncora, algoritmo, parâmetros, métricas, distribuição de erro, cobertura por domínio e estado accepted/degraded/rejected. Procrustes ortogonal é baseline experimental, não garantia topológica.

## Validação
Medir recall@k de vizinhos, trustworthiness/continuity, preservação de ranking, erro por domínio, estabilidade de clusters e desempenho downstream. Separar âncoras em treino/validação/teste. Cosseno médio isolado não basta.

## Consulta e migração
Políticas: same_epoch_only (default), use_validated_adapter, reencode_query e reencode_candidates. Respostas informam epoch de origem e transformação. Re-encoding é job explícito, retomável e rastreável; origem não é apagada antes da validação/publicação da nova representação.
