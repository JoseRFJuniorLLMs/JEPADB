# SPEC-000 — Visão, escopo e princípios

**Estado:** proposta normativa inicial | **Implementação:** Rust, workspace independente.

## Missão
Construir um banco de dados nativo para dados produzidos por JEPA e world models. Preservar estrutura espaço-temporal, relação contexto/alvo/ação/previsão, erro de previsão, incerteza e linhagem de cada amostra usada em treinamento ou avaliação.

JEPADB não é um vector database com campos adicionais. Seu modelo primário é uma experiência espaço-temporal versionada.

## Unidade lógica: experiência
Uma experiência contém identidade e proveniência da fonte, trajetórias, passos temporais, estados de contexto/alvo, patch grid, máscara, ação, previsão opcional, resíduo, incerteza, métricas de qualidade e identidade imutável do espaço latente/modelos produtores.

Um vetor global pode ser usado para busca aproximada, mas não substitui a grade de patches nem a experiência.

## Princípios obrigatórios
1. Durabilidade antes de otimização.
2. Todo tensor latente referencia um `space_epoch`.
3. Proveniência imutável de encoder, predictor, ação e transformações.
4. Reconstrução verificável com codec, versão, dependências e erro declarado.
5. Patches, máscaras, contexto, alvo, previsão, resíduo e ação são tipos nativos.
6. Índices são derivados e reconstruíveis a partir do log.
7. Dados suspeitos são colocados em quarentena, nunca descartados silenciosamente.
8. Backpressure explícito; ingestão não descarta silenciosamente.
9. Formatos persistidos são versionados e independentes de ABI Rust.
10. Nenhum número de desempenho é promessa sem benchmark reproduzível.

## Responsabilidades
JEPADB faz ingestão append-only, armazenamento de keyframes/patches/resíduos, codec preditivo, catálogo de epochs/modelos/shards, índices vetorial e espaço-temporal, grafo de transições, watchdog, Active Replay, consultas, entrega para PyTorch/JAX e recuperação/auditoria de linhagem.

Não treina encoder/predictor, não substitui PyTorch/JAX/CUDA e não infere causalidade científica automaticamente. Transições são evidências registradas, não prova causal.

## Perfis
- Embedded single-node: processo local, NVMe, sem serviço externo obrigatório.
- Server single-node: API de rede e múltiplos clientes.
- Distributed: fora do MVP; exige consenso, fencing, replicação e recuperação formalmente especificados.

## Gate do MVP
Recuperar após crash; detectar truncamento/corrupção; reconstruir patches dentro da tolerância; impedir comparação silenciosa entre epochs; excluir shards quarantined do replay padrão; retornar janelas temporais verificáveis; passar property/fault tests; publicar benchmarks reproduzíveis.
