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

---

# Detalhamento

**Estado:** implementado em `jepa-catalog` (épocas, papéis, âncoras e adaptadores) e `jepa-ingest` (troca de época ao vivo). O banco guarda e mede; quem roda os *encoders* é o cliente.

> **Propostas P3 e P4** ([DECISOES](../DECISOES.md#divergências-registradas)). P3: pesos novos do *encoder* são **sempre** época nova, mesmo com contrato geométrico idêntico, porque dimensão e normalização iguais não fazem dois espaços iguais. P4: o preditor pertence ao `ModelBundle`; trocá-lo não muda a época, só a surpresa e o codec.

## Quando nasce uma época

No pré-treino, a EMA muda o *encoder* a cada passo. Uma época por passo seria inútil. A política:

1. Época é um **ato de publicação**: alguém congela os pesos e registra.
2. Nada é gravado com pesos não registrados.
3. Publicar com frequência é escolha de quem treina. Sugestão: nos marcos de avaliação, ou quando a mudança medida nas âncoras passar de `epoch.publish_drift` (inicial: queda de 0,05 no recall@10 entre a versão publicada e a atual).

```rust
pub struct EncoderId {
    pub weights_sha256: [u8; 32],
    pub license: String,                 // ex.: "CC-BY-NC-4.0"
    pub ema_of: Option<[u8; 32]>,        // de qual encoder esta média veio
}

pub struct EpochSpec {
    pub context_encoder: EncoderId,
    pub target_encoder: EncoderId,       // igual ao de contexto = papel `shared`
    pub preprocess_sha256: [u8; 32],
    pub normalization: Normalization,
    pub latent_dim: u32,
    pub grid: (u16, u16),
    pub tubelet: (u16, u16, u16),        // tempo, altura, largura
    pub dtype: Dtype,
    pub metric: Metric,
    pub lossy_allowed: bool,
}

pub struct BundleSpec {                       // um por época e conjunto de modelos
    pub predictor_sha256: Option<[u8; 32]>,
    pub runtime_sha256: Option<[u8; 32]>,
    pub action_schema_sha256: Option<[u8; 32]>,
    pub critic_sha256: Option<[u8; 32]>,      // quem deu o custo
    pub max_horizon: u16,
}
pub enum Normalization { None, LayerNorm, L2 }
pub enum Dtype { Bf16, F16, F32 }
pub enum Metric { Cosine, L2 }
```

O número da época é dado pelo catálogo. A identidade é o *hash* de tudo o que define o espaço; registrar de novo o mesmo devolve a mesma época, com qualquer nome. A licença não muda a identidade: os mesmos pesos com outra licença, ou com outra permissão de perda, são `JEPA_E_CONFLICT`, para alguém olhar.

Estados da época: `registered` → `active` → `retired`. Ela vira `active` quando passa pelo conjunto de referência, **papel por papel** ([SPEC-006](06-collapse-watchdog.md)): o papel que ninguém conferiu não recebe escrita. Aposentada continua legível, e não recebe escrita.

### Encoder que continua treinando

Num robô com o *encoder* quase congelado, cada versão publicada é uma época. A troca não para a gravação: o cliente abre a trilha da época nova, e ela continua do passo em que a outra parou. Cada trecho diz de que época, papel e conjunto de modelos veio. Uma janela de treino não cruza a troca; quem precisa do trecho antigo no espaço novo o recodifica **antes** da troca: uma trilha só cresce para a frente, e depois dela o começo não entra mais (o catálogo recusa e diz).

Ao abrir a trilha, o cliente manda o *hash* dos pesos que está usando. Se não for o da época, recebe `JEPA_E_SPACE_MISMATCH` antes de gravar um vetor.

## Adaptador entre épocas

Uma consulta feita na época nova (E2) precisa procurar no acervo antigo (E1). Projeta-se só a **consulta**. Com as âncoras como linhas de `Z1` e `Z2`, e vetores normalizados:

```text
Procrustes:  Z1' Z2 = U S V'     W = U V'     consulta:  q1 = q2 W'
Ridge:       B = (Z2'Z2 + lambda I)^-1 Z2' Z1              q1 = q2 B
```

Procrustes exige a mesma dimensão e só gira e espelha. Ridge aceita dimensões diferentes. Os dois são **um mapa global**: não consertam mudança que varia conforme a cena.

**Cosseno alto nas âncoras não garante busca boa.** Simulação com dado sintético ([saída](contas/resultado-simulacoes.txt), S6):

| Mudança do *encoder* | p05 (Procrustes) | recall@10 | p05 (ridge) | recall@10 |
|---|---|---|---|---|
| Rotação pura | 1,000 | 1,000 | 1,000 | 1,000 |
| Rotação com ruído | 0,949 | 0,349 | 0,969 | 0,332 |
| Linear, não ortogonal | 0,946 | 0,468 | 1,000 | 0,546 |
| Não linear | 0,935 | 0,440 | 0,988 | 0,546 |

O limiar de 0,92 aprovaria todos. No terceiro caso o ridge acerta o vetor quase perfeitamente e ainda erra quase metade dos vizinhos, porque **os vizinhos de E1 não são os de E2**. Nenhum adaptador conserta isso.

A literatura aponta na mesma direção: adaptadores funcionam entre modelos parecidos e caem muito em mudança grande ([Drift-Adapter](../REFERENCIAS.md#drift-adapter)), e em quase todos os pares de outro estudo ficaram **abaixo do modelo antigo** ([migração completa](../REFERENCIAS.md#migração-completa)).

## Recodificar ou adaptar

Compare três coisas nas consultas de teste, com a resposta certa vinda do *encoder* novo sobre uma amostra recodificada: o adaptador; o modelo antigo puro, se ainda roda; e buscar com o adaptador e recodificar só os finalistas.

| Situação | Decisão |
|---|---|
| Uso é treino (U1) | **Recodificar sempre.** Adaptador não serve para alvo de treino |
| A mídia original não existe mais | Adaptador, com a perda declarada; ou manter a consulta em E1 |
| Modelo antigo ainda roda e ganha do adaptador | Consultar com o antigo |
| recall@10 do adaptador ≥ `adapter.min_recall` (0,90) em **todos** os domínios | `accepted` |
| Entre `adapter.degraded_recall` (0,70) e 0,90 | `degraded`: só a pedido, recodificando finalistas |
| Abaixo | `rejected`: recodificar |

A decisão sai do **pior** domínio: um adaptador ótimo na rua e ruim no campo é ruim. Os limites do dia ficam gravados com a medida. O adaptador guarda a versão do conjunto de âncoras; se alguém pedir a exclusão de uma âncora, o conjunto ganha versão nova, e a resposta da consulta avisa que o adaptador é de antes.

Recodificar por ordem: trajetórias mais consultadas e de maior prioridade, mais uma amostra uniforme. Só as de alta surpresa deixaria o acervo novo enviesado. O adaptador adia o custo; não o elimina.

### Recodificar sem parar

1. O cliente lê a mídia, roda o *encoder* novo e grava outra trilha da mesma trajetória, desde o começo, na época nova. As duas convivem.
2. Uma queda não perde o caminho: o catálogo diz que passos ainda faltam na época nova.
3. Com a trilha nova inteira, um evento (`track_retired`) tira a antiga. Antes disso o catálogo recusa. Os arquivos saem na coleta, quando nenhum retrato os usa.

## Requisitos

- **JEPA-0005-R1** Pesos novos do *encoder* DEVEM gerar época nova.
- **JEPA-0005-R2** A época DEVE ser identificada pelo *hash* dos pesos e do pré-processamento, nunca pelo nome.
- **JEPA-0005-R3** Operação entre épocas ou papéis sem adaptador DEVE devolver `JEPA_E_SPACE_MISMATCH`.
- **JEPA-0005-R4** O estado `accepted` DEVE exigir recall@k medido em consultas que não entraram no ajuste. Cosseno sozinho NÃO DEVE aprovar.
- **JEPA-0005-R5** Resultados de épocas diferentes DEVEM vir em listas separadas, com a época e o adaptador. Distâncias de espaços diferentes NÃO DEVEM ser ordenadas juntas.
- **JEPA-0005-R6** Adaptador NÃO DEVE ser composto com outro (E3→E2→E1).
- **JEPA-0005-R7** O conjunto âncora DEVE guardar **mídia bruta**, com cobertura por domínio, dividido em ajuste, validação e teste.
- **JEPA-0005-R8** A licença do *encoder* DEVE constar da época e sair junto de toda exportação.
- **JEPA-0005-R9** Recodificar DEVE criar segmentos novos sem apagar os antigos até a publicação.

## Falhas e recuperação

| Falha | Resposta |
|---|---|
| Cliente manda vetor com época errada, mas dimensão certa | Indetectável só pela forma. O cliente confere o *hash* dos pesos ao abrir a sessão, e o vigia compara com a linha de base |
| Âncora apagada por pedido de exclusão | O conjunto ganha versão nova; adaptadores antigos ficam marcados |
| Recodificação interrompida | Retoma do primeiro passo que falta na época nova |

## Critérios de aceitação

- Dois registros com mesmo nome e pesos diferentes geram épocas diferentes; mesmos pesos, a mesma (cobre JEPA-0005-R1 e JEPA-0005-R2).
- Consulta cruzada sem adaptador falha; com adaptador, vem em lista própria (cobre JEPA-0005-R3 e JEPA-0005-R5).
- Os quatro casos da simulação: só a rotação pura é aceita (cobre JEPA-0005-R4).
- Composição é recusada; âncora sem mídia é recusada (cobre JEPA-0005-R6 e JEPA-0005-R7).
- A exportação traz a licença (cobre JEPA-0005-R8).
- Queda no meio da recodificação não deixa passo sem dono nem duplicado (cobre JEPA-0005-R9).

## Migração do I-JEPA-Agro

Hoje ele guarda a média dos *patches* por imagem e identifica o modelo pelo **nome**. Para entrar no JEPADB: registrar a época pelo *hash* dos pesos, com a licença CC-BY-NC-4.0; cada imagem vira trajetória de um passo; e o vetor médio entra como resumo. Os *patches* são calculados lá e não gravados: gravá-los exige rodar o modelo de novo.

## Questões em aberto

- **Q1. Os pisos 0,90 e 0,70.** São palpite. Recomendação: ajustar pelo efeito na tarefa final.
- **Q2. Tamanho do conjunto âncora.** O documento de engenharia sugere de 10 a 50 mil. Recomendação: começar com 20 mil, que é o que o Drift-Adapter usa por padrão, e medir a curva.
