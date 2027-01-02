# SPEC-000 — Visão, escopo e princípios

**Estado:** em implementação | **Implementação:** Rust, produto e repositório próprios, código do zero, com o desenho e as lições do HeraclitusDB ([SPEC-011](11-reaproveitamento-heraclitusdb.md)).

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

---

# Detalhamento

## Para que serve, e para que não serve

Esta é a condição mais importante do projeto. No pré-treino do *encoder*, os pesos mudam a cada passo, e no [I-JEPA](../REFERENCIAS.md#i-jepa) e no [V-JEPA](../REFERENCIAS.md#v-jepa) o alvo sai de uma média móvel (EMA) que também muda. Um latente gravado há mil passos já não é o que o modelo atual produziria. **Guardar latentes não acelera esse laço.**

| Uso | *Encoder* | O que o JEPADB entrega |
|---|---|---|
| **U1** Treinar preditor ou modelo de mundo | congelado | Latentes, ações e pesos de amostragem. O *encoder* roda uma vez por dado |
| **U2** Planejar e recuperar trajetórias | congelado | Trechos reais parecidos com o estado atual |
| **U3** Vigiar produção | congelado | Surpresa, mudança de domínio, colapso |
| **U4** Pré-treinar o *encoder* | muda sempre | **Referência à mídia bruta**, escolhida por prioridade. Nunca latente velho |
| **U5** Dado ao vivo: robôs, agentes e câmeras em campo | congelado | Gravar enquanto acontece, com versão e proveniência, e consultar o que acabou de entrar |

O [V-JEPA 2-AC](../REFERENCIAS.md#v-jepa-2) é exemplo público de U1. O primeiro alvo do JEPADB é U1, em uma máquina.

**O *encoder* que muda de vez em quando** (às vezes dito "semicongelado") cabe na mesma regra: ele fica parado entre dois *checkpoints*, e cada *checkpoint* novo abre outra época.

### A camada que falta entre o vídeo e o treino

O JEPADB **não substitui o arquivo de vídeo**. É a camada viva de memória latente e trajetórias, ao lado dele.

| Como se guarda hoje | Serve bem para | O que fica por conta de *script* |
|---|---|---|
| Vídeo (`.mp4`) mais Parquet | Arquivo original, ver e refazer | Decodificar de novo a cada época de treino, alinhar ação e quadro pelo relógio |
| WebDataset (`.tar`) | Ler em sequência um conjunto fechado | Acrescentar, corrigir, escolher por conteúdo |
| HDF5 | Matriz grande com acesso por faixa | Escrita ao vivo com leitura ao mesmo tempo, versão, linhagem |

O que nenhum deles traz pronto: saber qual *encoder* gerou cada número e recusar a mistura, sortear pelo erro do preditor com o peso que corrige o viés, e tirar do treino o trecho suspeito sem apagá-lo. Não comparamos velocidade: isso espera medida ([SPEC-010](10-testes-e-roadmap.md)).

### Apagar o vídeo prende o trecho à época

Exemplo: uma fábrica grava a esteira 24 horas por dia e apaga o vídeo depois de 30 dias. Os latentes daqueles dias continuam servindo **enquanto o *encoder* for o mesmo**. Quando ele mudar, aquele trecho não pode ser refeito: fica na época antiga, e só se compara com a nova por adaptador, com perda.

Por isso a retenção da mídia e a do latente se decidem juntas, e apagar a mídia é avisado (JEPA-0000-R8).

**O latente pode ser maior que o vídeo.** Com 256 *patches* de 1.024 dimensões em 2 bytes, a 10 passos por segundo, são 5,24 MB/s (41,9 Mbit/s) por fluxo. Por isso toda trajetória aponta para a mídia de origem quando ela existe, e o banco precisa saber descartar e recalcular.

## Onde o JEPADB entra em um agente

A figura segue os módulos da [arquitetura de agente autônomo de LeCun](../REFERENCIAS.md#arquitetura-de-agente-autônomo). Lá há uma memória **de curto prazo**, com estados e o custo de cada um. O JEPADB é **inspirado** nela e não é ela: guarda em disco, por muito tempo, para treinar e consultar depois.

```mermaid
flowchart TB
    ENV(["Mundo: câmera, robô"]) -->|vídeo, sensores| PERC["Percepção<br/>encoder congelado"]
    PERC -->|estado latente| WM["Modelo de mundo<br/>preditor"]
    WM -->|estado previsto| COST["Custo e crítico"]
    COST --> ACTOR["Ator: escolhe a ação"]
    ACTOR -->|ação| ENV
    CFG["Configurador"] -.-> PERC & WM & COST

    subgraph DB["JEPADB: memória de longo prazo"]
        LOG[("Blocos e log:<br/>estados e ações em sequência")]
        SINAL["Anotações: surpresa,<br/>incerteza, custo"]
        VIGIA["Vigia: marca o trecho suspeito,<br/>sem parar a gravação"]
        SAIDA["Replay e busca exata"]
        PREV["Previstos: codec, índice aproximado,<br/>rollouts, adaptador entre épocas"]
        LOG --> VIGIA --> SAIDA
        SINAL --> SAIDA
        SAIDA -.-> PREV
    end

    PERC -->|estado, época, ponteiro do vídeo| LOG
    ACTOR -->|ação executada| LOG
    WM -->|surpresa, incerteza| SINAL
    COST -->|custo| SINAL
    SAIDA -->|janelas com peso| WM
    SAIDA -->|trechos com custo| COST
    SAIDA -->|estados parecidos e o que veio depois| ACTOR

    classDef previsto stroke-dasharray: 5 5
    class PREV previsto
```

Quem calcula fica fora do banco: o modelo prevê, o crítico dá o custo, e os dois mandam o resultado. O que o banco liga é **sequência observada**, e não causa.

## Quem calcula o quê

| Tarefa | Treinador | Banco |
|---|---|---|
| Rodar *encoder* e preditor | sim | **não**, no MVP |
| Previsão, resíduo, incerteza, custo | calcula e envia | guarda, confere forma e faixa |
| Saúde dos vetores (colapso) | — | sim |
| Comprimir | — | sim, sem rede neural no MVP |
| Índice, amostragem, peso de importância | — | sim |
| Erro novo depois de treinar | envia como anotação | usa na próxima tabela de prioridades |

## Glossário

| Termo | Significado |
|---|---|
| **Patch / tubo** | Pedaço quadrado do quadro; em vídeo, pega alguns quadros seguidos. Vira um vetor |
| **Passo** | Estado latente completo de um instante (`LatentStep`) |
| **Trajetória** | Passos seguidos de uma fonte: real, simulada ou imaginada |
| **Época** (`space_epoch`) | Versão do espaço latente. Só se comparam vetores da mesma |
| **Papel** | `context`, `target` ou `shared`: qual *encoder* produziu o vetor |
| **Resíduo do modelo** | Alvo menos previsão do modelo. Dá a **surpresa** |
| **Resíduo do codec** | Alvo menos a referência usada para comprimir. Não é surpresa |
| **Bloco** | Passos seguidos de uma trajetória gravados juntos. Unidade de commit, leitura e cifra |
| **Shard** | Arquivo com muitos blocos da mesma época e papel |
| **Segmento** | Trecho contínuo de passos de uma trajetória, em uma época e papel, com um só estado de saúde |
| **Keyframe** | Passo guardado inteiro, sem depender de outro |
| **Log** | Registro só de acréscimo; único ponto de commit |
| **LSN** | Posição no log. A versão do catálogo é um LSN |
| **Rollout** | Sequência de estados a partir de um ponto, gravada ou imaginada |

## Requisitos

- **JEPA-0000-R1** O JEPADB DEVE ter um único ponto de commit, e nenhum serviço externo PODE ser necessário para decidir se um dado existe.
- **JEPA-0000-R2** Todo vetor DEVE carregar época e papel. Comparar espaços diferentes sem adaptador aprovado DEVE dar erro.
- **JEPA-0000-R3** Toda resposta com aproximação, adaptador ou perda de compressão DEVE dizer isso.
- **JEPA-0000-R4** O MVP DEVE funcionar em uma máquina, sem GPU e sem rede externa.
- **JEPA-0000-R5** Todo limiar DEVE ser parâmetro com nome, valor inicial e medição que o ajuste.
- **JEPA-0000-R6** No uso U4, o JEPADB DEVE devolver referência à mídia, e DEVE recusar latente de época antiga como alvo.
- **JEPA-0000-R7** No MVP, o banco NÃO DEVE executar rede neural.
- **JEPA-0000-R8** Quando a mídia de origem for dada como apagada, o banco DEVE dizer quantos passos ficam presos à época em que foram gerados (fase 5).

**DEVE** é obrigação, **PODE** é opção, **NÃO DEVE** é proibição.

## Critérios de aceitação

- Gravar, derrubar o processo e reler, sem GPU e sem rede (cobre JEPA-0000-R1, JEPA-0000-R4 e JEPA-0000-R7).
- Comparar épocas ou papéis diferentes devolve `JEPA_E_SPACE_MISMATCH` (cobre JEPA-0000-R2).
- Toda resposta aproximada traz a marca e o erro conhecido (cobre JEPA-0000-R3).
- Pedir lote no modo de pré-treino devolve só referências à mídia (cobre JEPA-0000-R6).
- Todo parâmetro citado nas specs está na tabela da [SPEC-010](10-testes-e-roadmap.md) ou na spec que o define, com valor inicial (cobre JEPA-0000-R5).

## Questões em aberto

- **Q1. Limite por máquina.** Recomendação: prometer até 20 fluxos de referência até medir no equipamento real.
