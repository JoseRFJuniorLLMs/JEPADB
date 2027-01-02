# SPEC-001 — Arquitetura geral

## Arquitetura
JEPADB é um motor único. O log é fonte de verdade; catálogo, shards e índices são projeções versionadas e reconstruíveis.

```text
SDK Rust / Python / PyTorch / JAX
             |
        API / Query
             |
  Planner + Replay + Retrieval
             |
 Epoch Registry | Watchdog | Codec
             |
 Ingest -> MemTable -> WAL -> Immutable Log
             |                       |
         Hot Buffer              Shard Builder
                                      |
                   Patch Store + Transition Graph
                                      |
                Vector Index + Spatial/Temporal Index
                                      |
                    Manifest + Catalog Snapshots
```

## Escrita
1. Validar schema, dimensões, dtype, máscara e epoch.
2. Validar proveniência e referências de modelo.
3. Reservar LSN e IDs.
4. Serializar registro canônico.
5. Acrescentar ao WAL e sincronizar conforme write concern.
6. Publicar no MemTable e buffer.
7. Atualizar estatísticas do Watchdog.
8. Responder somente após durabilidade exigida.
9. Workers constroem shards e índices derivados.
10. Manifest publica artefatos e snapshot de catálogo atomicamente.

A consulta distingue dados duráveis ainda não indexados de dados materializados.

## Leitura
Leitor fixa snapshot MVCC, resolve epoch/shards/índices visíveis, busca candidatos, aplica filtros, reconstrói keyframes/resíduos, valida checksums e retorna payload, proveniência e estado de reconstrução. GC não remove artefatos referenciados por snapshots ativos.

## Consistência
- WAL/registro canônico: forte conforme write concern.
- Catálogo: snapshot MVCC publicado atomicamente.
- Índices: eventual, com watermark LSN.
- Watchdog: decisão de elegibilidade versionada e rastreável.
- Replay: apenas shards elegíveis e watermark explícito.
- Object store distribuído: fora do MVP.

## Identidade e ordenação
Todo registro tem LSN, event_id, trajectory_id, step_index, space_epoch_id, model_bundle_id, ingest_time e timestamp de origem opcional. Timestamp de parede não define causalidade.

## Backpressure
Buffer limitado por bytes/tempo. Sob saturação, aplicar backpressure ou erro explícito; nunca descartar silenciosamente. Expor tamanho de fila, atraso e watermark.

---

# Detalhamento

> **Proposta P1 e P2** ([DECISOES](../DECISOES.md#divergências-registradas)). O desenho acima mostra MemTable, WAL, log imutável e manifesto como peças separadas. Abaixo há **um log só**, e o tensor grande fica em arquivo próprio, nomeado pelo log.

```mermaid
flowchart TB
    C["Cliente: treinador, robô, câmera"] -->|latentes, ações, resíduos| I[jepa-ingest]
    subgraph P[Um processo]
        I -->|1. grava e sincroniza| F[("Shards: blocos latentes")]
        I -->|2. um evento de commit| L[("Log: único ponto de commit")]
        L --> K["jepa-catalog: retrato em RAM"]
        K --> X[Índices e transições]
        K --> W["Fundo: vigia, compactação, índices"]
        W -->|arquivo novo, depois evento| L
        X --> Q[Consulta e replay]
        F --> Q
    end
    Q -->|Arrow Flight| T[PyTorch, JAX, planejador]
```

**Primeiro o arquivo, depois o evento.** Uma queda entre os dois deixa um pedaço de arquivo que ninguém enxerga, e a coleta apaga. Não existe "o catálogo diz que há, mas o dado não está lá".

## Ordem exata da escrita

1. Validar forma, tipo, época, máscaras e números não finitos.
2. Acrescentar os blocos ao shard aberto da época e papel, com checksum.
3. Sincronizar os arquivos tocados, um `fsync` por arquivo e por grupo.
4. Gravar **um** registro no log com os endereços e *hashes* de todos os blocos do grupo. Um registro é uma transação: vale inteiro ou não existe.
5. Esperar o disco confirmar o log, e a marca que diz até onde ele foi confirmado ([SPEC-008](08-durabilidade-e-recuperacao.md#a-marca-de-durabilidade)).
6. Publicar o novo retrato do catálogo.
7. Responder ao cliente.

O LSN nasce no passo 4, e não antes: o log é quem o dá.

Antes do passo 2, cada bloco do grupo é aplicado a uma **cópia** do retrato. O que o catálogo recusaria é recusado ali, sozinho, sem levar os outros do grupo. Assim o log nunca tem um evento que o catálogo não consegue aplicar, e a reaplicação não pode falhar por isso.

Reenviar depois de uma queda é seguro: se o passo já existe com o mesmo conteúdo, a resposta é sucesso; com outro, é `JEPA_E_CONFLICT`.

## Requisitos

- **JEPA-0001-R1** A resposta de sucesso DEVE vir depois dos passos 3 e 5.
- **JEPA-0001-R2** O catálogo em RAM DEVE ser função só do log: mesma sequência de eventos, mesmo catálogo, *hash* igual. O nome de trajetória cifrada, que se abre na memória com a chave, não entra nessa conta ([SPEC-008](08-durabilidade-e-recuperacao.md#o-nome-da-trajetória)).
- **JEPA-0001-R3** O leitor DEVE usar um retrato imutável do começo ao fim. Troca de retrato NÃO DEVE bloquear leitura.
- **JEPA-0001-R4** Índice atrasado DEVE declarar seu LSN, e a consulta DEVE completar com os passos mais novos ou avisar que faltam.
- **JEPA-0001-R5** Com a fila cheia, a ingestão DEVE responder `JEPA_E_BUSY` com tempo sugerido. NÃO DEVE descartar em silêncio.
- **JEPA-0001-R6** Uma trajetória DEVE ter um só escritor por vez. Escritor substituído DEVE ser recusado por cerca: `writer_token` é um contador por trajetória, que sobe a cada troca.
- **JEPA-0001-R7** `step_index` DEVE ser contínuo na trajetória. Buraco de captura é gravado como passo com todos os *patches* ausentes.

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `ingest.commit_interval_ms` | 50 | Espera máxima para juntar blocos em um commit. Sem nenhum outro bloco se enchendo, não espera |
| `ingest.max_block_delay_ms` | 200 | Espera máxima de um passo dentro do bloco |
| `ingest.queue_max_bytes` | 256 MiB | Teto da fila; cerca de 50 s de um fluxo de referência |
| `ingest.max_block_steps` | 16 | Passos em um bloco |
| `ingest.max_block_bytes` | 32 MiB | O bloco fecha antes de passar disto |
| `ingest.max_group_bytes` | 64 MiB | O que um commit leva de uma vez; com isto na fila, ele não espera o intervalo |

A confirmação demora até `max_block_delay_ms` + `commit_interval_ms` + os dois `fsync`. É a janela de perda numa queda, e só atinge passos **não confirmados**.

## Invariantes

- **I1.** Evento confirmado sem bloco legível é corrupção, e é reportado.
- **I2.** Bloco sem evento não aparece em nenhuma leitura.
- **I3.** Para cada época, papel, trajetória e passo há no máximo um bloco visível em cada versão do catálogo.

## Medido com tudo ligado

Vinte robôs gravando sem parar durante 194 s, com o vigia, a busca exata e o sorteio trabalhando juntos: 4 milhões de passos pequenos (4 KiB), cifrados, 18,5 GB. Máquina virtual de 4 núcleos, uma execução ([saída e comando](contas/resultado-carga.txt)).

| | 400 mil passos | 4 milhões |
|---|---|---|
| Passos gravados por segundo | 21 mil | 23,5 mil |
| Resposta ao robô, mediana e 99 % | 60 e 71 ms | 59 e 83 ms |
| Memória do processo, com o índice de busca | 155 MB | 1.311 MB |
| Abrir com *checkpoint* | 20 ms (medida à parte) | 206 ms |
| Abrir sem *checkpoint* | 54 ms (medida à parte) | 591 ms |

A velocidade não cai com o acervo. A memória cresce perto de 320 bytes por passo, e 256 deles são o vetor que a busca exata guarda; o resto é catálogo, e memória que o alocador segura para usar de novo. Nada disto vale para o passo de referência, de 512 KB, nem para dias seguidos: isso ainda não foi medido.

## Critérios de aceitação

- Derrubar o processo em cada uma das 7 etapas, 1.000 vezes: todo passo confirmado volta, nenhum não confirmado aparece pela metade (cobre JEPA-0001-R1).
- Reaplicar o log do zero dá o mesmo *hash* de catálogo que o *checkpoint* (cobre JEPA-0001-R2).
- Leitura longa durante 100 compactações devolve os mesmos bytes (cobre JEPA-0001-R3).
- Consulta feita logo após a confirmação encontra o passo novo, com o índice parado (cobre JEPA-0001-R4).
- Com disco lento simulado, a RAM não passa do teto e o cliente recebe `JEPA_E_BUSY` (cobre JEPA-0001-R5).
- Dois escritores na mesma trajetória: só o do último `writer_token` grava (cobre JEPA-0001-R6 e JEPA-0001-R7).

## Questões em aberto

- **Q1. Confirmar por passo ou por bloco?** Recomendação: por bloco, com 200 ms. Quem precisar de menos reduz o parâmetro e paga em `fsync`.
