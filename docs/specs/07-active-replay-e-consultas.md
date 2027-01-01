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
