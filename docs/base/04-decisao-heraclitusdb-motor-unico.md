# Mensagem do dono, 01/01/2027 19:19 (resumo fiel) - é a MAIS NOVA e vale sobre as anteriores
"Faz muito mais sentido": usar o HeraclitusDB como ÚNICO motor do JEPADB. No I-JEPA-Agro já se roda I-JEPA ViT-G/16, média dos patch tokens com normalização L2, e cada imagem com o seu embedding vai para o HeraclitusDB.
O que ele diz que já existe: log imutável append-only (WAL + histórico); grafo causal por parents em ULID (observação, ação, previsão, resíduo); crate heraclitus-index-vector (HNSW); Arrow Flight (além de gRPC, REST e PostgreSQL wire); auditoria e reprodutibilidade (eventos imutáveis, reconstruir que estados treinaram cada checkpoint).
O que falta estender, quatro crates/extensões:
1. Particionamento por space_epoch no heraclitus-index-vector (sub-índices por hash do checkpoint; projetor Procrustes na consulta entre épocas).
2. Codec de patches por resíduo no payload do evento: scene_vec indexado + bloco binário em 3 níveis (00 elidido, 01 resíduo SQ4, 10 BF16), parents (ULID) apontando ao keyframe anterior.
3. Collapse Watchdog na porta de ingestão: O(d), Welford + sketching, valida cada lote antes de selar, quarentena.
4. Operador de Active Replay no Arrow Flight: percorre o rio por surprise_l2 e incerteza epistêmica, teto por fonte, devolve janelas de H passos pela cadeia de parents.
Objetivo: um motor só, sem escrita dupla, sem PostgreSQL, sem grafo causal separado.
