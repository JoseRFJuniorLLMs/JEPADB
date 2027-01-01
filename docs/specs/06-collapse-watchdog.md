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
