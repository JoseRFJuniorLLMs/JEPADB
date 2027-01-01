# Decisões arquiteturais

1. **Projeto independente:** JEPADB é novo SGBD/repositório, não módulo incorporado ao HeraclitusDB.
2. **Heraclitus como referência:** aproveitar experiência de log, WAL, recovery, catálogo, índices derivados, proveniência e Flight; não depender de suas crates.
3. **Crates novas:** todas as crates internas JEPADB serão escritas como projeto próprio; sem copiar/renomear nem wrappers vazios.
4. **Sem PostgreSQL:** catálogo e durabilidade pertencem ao motor, sem escrita dupla.
5. **Log como fonte de verdade:** shards, catálogo materializado e índices são derivados.
6. **Epoch explícito:** não comparar espaços latentes incompatíveis silenciosamente.
7. **Codec honesto:** quantização declara erro; predictor ausente/incompatível gera erro/fallback explícito.
8. **ANN em resumos/âncoras:** patch index global não é default.
9. **Distribuição fora do MVP:** Raft/object-store só após especificação de consistência.
10. **Números são hipóteses:** limiares, compressão, latência e overhead precisam ser medidos.
11. **Interoperabilidade opcional:** import/export/adapters documentados não significam compartilhar crates ou formato privado.

## Ajuste do dono, 01/01/2027

**Banco separado, usando o que já está pronto do HeraclitusDB.** Isto corrige as decisões 2, 3 e 11: o JEPADB continua um produto próprio, mas depende de crates do HeraclitusDB quando elas servem sem torcer o modelo do JEPA. A lista, crate por crate, está na [SPEC-011](specs/11-reaproveitamento-heraclitusdb.md).

Leitura vigente das três:

- **2.** Depender de `heraclitus-log`, `-core`, `-views`, `-crypto` e `-index-vector`, presas pela tag `v6.0.0`. Do resto, só o desenho.
- **3.** São novas as crates do que é próprio do JEPA. O log não é reescrito.
- **11.** Os formatos do bloco, do shard e da API são próprios. O arquivo do **log** é o do HeraclitusDB.

## Histórico da arquitetura

| Nº | Proposta | Resultado | Por quê |
|---|---|---|---|
| H1 | PostgreSQL para o catálogo, mais shards em arquivo | Recusada | Dois lugares decidindo o que existe, dois modos de falhar, duas cópias de segurança para casar |
| H2 | Motor nativo: `MANIFEST` com CRC32C, *checkpoint*, retrato em RAM, coleta por referência | Aceita como desenho | Continua valendo; muda quem implementa o log |
| H3 | HeraclitusDB como motor único, com extensões dentro dele | Substituída | Prendia o produto ao outro |
| H4 | Banco separado, sem nenhuma crate do HeraclitusDB | Corrigida no mesmo dia | Refazer log, recuperação e cifra: mais de 31 mil linhas só no log |
| H5 | **Banco separado, reaproveitando o que serve** | **Vale** | Produto próprio, com um log já testado |

## Divergências registradas

Pontos em que o detalhamento discorda do texto inicial das specs. O texto inicial foi mantido; a proposta está marcada nele. **Valem como recomendação até o dono confirmar.**

| Nº | Texto inicial | Proposta | Motivo |
|---|---|---|---|
| P1 | WAL, log imutável e manifesto são peças diferentes | Um log só. O "manifesto" são tipos de evento nele, mais *checkpoint* da vista | Dois logs exigem ordem entre eles, e a dúvida de qual vale volta |
| P2 | O registro canônico leva o payload | O registro leva o bloco pequeno, ou o *hash* e o endereço do bloco grande | Medida: 132 contra 1.074 MB/s |
| P3 | Novo *checkpoint* pode manter a época se o contrato geométrico for idêntico | Pesos novos do *encoder*, época nova, sempre | Mesma dimensão e mesma normalização não garantem o mesmo espaço |
| P4 | A época inclui o *hash* do preditor | O preditor fica no `ModelBundle`. Trocar só o preditor não muda a época | Os vetores gravados continuam iguais; só surpresa e codec mudam |
| P5 | 23 crates | 10 no MVP; as outras quando houver código para elas | Crate vazia é custo sem uso |
| P6 | `MASKED`: ausente ou mascarado | Só ausente ou inválido | O mascarado é o alvo do treino. Descartá-lo apaga o que se quer prever |
| P7 | Saúde por shard | Saúde por segmento | Um shard mistura fontes; uma câmera parada não pode tirar as outras do treino |
| P8 | Codec antes do replay | Experimento de valor e replay antes do codec | Ver a [SPEC-010](specs/10-testes-e-roadmap.md) |

## Ajustes feitos nas análises de partida


| Nº | O que estava escrito | O que ficou, e por quê |
| --- | --- | --- |
| A1 | Guardar latentes serve ao treino JEPA em geral | Só serve com *encoder* congelado. No pré-treino o JEPADB devolve mídia bruta ([SPEC-000](specs/00-visao-e-principios.md)) |
| A2 | 5,12 GB/s e 442 TB/dia | 5,24 GB/s e 453 TB/dia. A conta misturava 512 KB com 512 KiB |
| A3 | Mais de 20 TB de RAM para o índice por *patch* | Fecha: 20,05 TB com 32 arestas. Com 64 arestas na camada de base, 21,2 TB; e 4 bytes não endereçam 9,2 bilhões de nós, então seriam 23,6 TB. A conclusão (nunca indexar *patch*) continua |
| A4 | SQ4 em 544 bytes com `scale` e `zero_point` | Só fecha com escala de 2 bytes **sem** `zero_point`. Com ele são 560. Ficou simétrico |
| A5 | ~175 KB por passo e ~3 vezes menor | Fecha: 172,5 kB e 3,05 vezes, **se** a mistura 50/30/20 for real. Ela não foi medida |
| A6 | `Float16` do Arrow guardando BF16 | São formatos diferentes. BF16 vai em bytes com o tipo declarado. Para valores próximos de N(0,1), binary16 erra 8 vezes menos com os mesmos 2 bytes |
| A7 | Erros do nível `01` se somam, e o keyframe resolve | Só em malha aberta. Prevendo a partir do estado **reconstruído** o erro não se soma. O keyframe limita o custo de acesso e o estrago de uma corrupção |
| A8 | Nível `00` reconstruído por previsão **ou** cópia | O formato marca qual, *patch* a *patch* |
| A9 | Nível `11` para *patch* mascarado ou ausente | Só ausente. Mascarado é justamente o alvo do treino, e a máscara é sorteada a cada uso |
| A10 | "Perda zero" no nível `10` | Zero em relação ao tipo declarado da época, não ao valor original em `f32` |
| A11 | Surpresa com três definições | Uma só, relativa e sem unidade ([SPEC-003](specs/03-modelo-de-dados-e-formato.md)) |
| A12 | Surpresa gravada na linha do shard | Vira anotação à parte. Ela é calculada depois e muda com o preditor |
| A13 | Filtro por região lê só os *patches* pedidos | Não com previsão por rede: ela precisa do quadro inteiro para decodificar |
| A14 | Um vetor de cena por passo no índice | Por padrão, só keyframes. Todo passo em 1.000 fluxos são 864 milhões de vetores por dia |
| A15 | Variância baixa indica colapso | Não prova. Uma cena parada também tem variância baixa; um espaço de posto 12 passa no piso de 0,25. Usamos posto efetivo e um conjunto fixo de referência |
| A16 | 512 pares de dimensões e esboço com r=32 | 512 pares são 0,1 % dos 523.776, e a medida muda se a base girar. Um esboço de 32 não enxerga posto acima de 32 |
| A17 | p05 do cosseno ≥ 0,92 basta para usar o adaptador | Não. Na simulação, p05 de 0,946 deu recall@10 de 0,47. O adaptador só é aprovado com recall medido |
| A18 | Prioridade = α·surpresa + β·incerteza | A soma não impede o ruído de dominar. Ficou produto |
| A19 | Peso `(N·p_i)^-β` | Precisa da probabilidade da **mistura** 50/30/20. Com só `p_i`, a simulação mostra viés de −4,1 %; com a mistura, +0,1 % |
| A20 | Grafo CSR para toda transição | A sequência é implícita. CSR só para ramos e ligações explícitas |
| A21 | Menos de 2 ms, menos de 2 % de CPU, e os limiares | Hipóteses. Viraram parâmetros com medição |
| A22 | Leitura sem cópia até a GPU por `mmap` ou GPUDirect | São caminhos diferentes, e nenhum é ganho garantido ([SPEC-009](specs/09-api-e-integracao-ml.md)) |
| A23 | Lance ou Parquet como formato do shard | Bloco binário próprio, porque o bloco é também a unidade de commit e de cifra. Arrow na entrega; Parquet e Lance como exportação |
| A24 | Limiares e saúde por shard | Saúde por **segmento**: um shard mistura muitas fontes, e uma câmera parada não pode tirar as outras do treino |
| A25 | Ação da linha `t` leva de `t-1` a `t` (documento 2) e `a_t` leva de `t` a `t+1` (documento 1) | As duas valem, com nomes diferentes: `a_t` na matemática e `action_in` na linha ([SPEC-003](specs/03-modelo-de-dados-e-formato.md)) |

Os números vêm de [dimensionamento](specs/contas/resultado-dimensionamento.txt) e [simulações](specs/contas/resultado-simulacoes.txt). As simulações usam dado sintético: mostram que o problema **pode** acontecer, não que vai acontecer com um modelo real.

## Decisões que dependem do dono

### D1. Licença

O HeraclitusDB é `GPL-2.0-only`, com uma [exceção](https://github.com/JoseRFJuniorLLMs/HeraclitusDB/blob/main/GPL-EXCEPTION.md) que permite combiná-lo com software sob Apache-2.0. Um programa que **liga** crates dele e é **distribuído** segue, no conjunto, a GPL 2.0. Uso interno, sem distribuir, não aciona isso.

Enquanto este repositório não tiver arquivo de licença, terceiros não recebem permissão expressa para usar, modificar ou distribuir o JEPADB, mesmo ele sendo público.

| Opção | O que muda | Contra |
|---|---|---|
| **a)** JEPADB `GPL-2.0-only`, com a mesma exceção | Nada a resolver | Quem evita GPL não embute; não combina com código GPL-3.0 ou AGPL |
| **b)** O autor libera as nove crates da árvore (cinco diretas e quatro arrastadas) também sob licença permissiva | O JEPADB pode ser Apache-2.0, ou comercial | Só o titular de todo o código delas pode fazer isso |
| **c)** Servidor em GPL; formato, protocolo e cliente Python em licença permissiva | Quem treina usa o cliente sem herdar a GPL | O cliente não pode usar código de lá |

**Perguntas ao dono:** você é o único titular dessas nove crates? O histórico do HeraclitusDB mostra commits seus e alguns assinados por ferramentas de IA; confirme se não houve outra pessoa. E quer que empresas possam embutir o JEPADB sem abrir o código delas?

**Recomendação:** (b) se a resposta às duas for sim; senão (a) com (c). Isto é leitura técnica, não parecer jurídico.

### D2. Uso comercial dos modelos

O *checkpoint* `facebook/ijepa_vitg16_22k`, usado no I-JEPA-Agro, é **CC-BY-NC-4.0**, segundo o README daquele projeto: **não permite uso comercial**. Recomendação: tratar os latentes gerados por ele como sujeitos à mesma restrição até haver parecer, e registrar a licença do *encoder* em cada época. Um produto comercial precisa de *encoder* com outra licença.

### D3. Banco ou treinador: quem calcula

Recomendação: no MVP, o **treinador** calcula previsão, resíduo e incerteza, e envia. O **banco** guarda, confere forma e saúde, indexa e amostra. Rodar o preditor dentro do banco fica para depois.

### D4. Tipo numérico padrão

BF16 ou binary16. Recomendação: gravar no tipo que o *encoder* produziu. Se ele produz `f32`, usar binary16 quando a época for normalizada.

### D5. Quanto guardar

Recomendação: 30 dias na camada morna; depois, inteiros só os segmentos de maior prioridade e uma amostra uniforme. O resto volta a ser referência à mídia.

### D6. Dado pessoal

Que fontes têm pessoas, com que base legal e por quanto tempo? Recomendação: cifra por trajetória desde o primeiro dia para toda fonte que não seja declarada sem pessoas.

### D7. Domínio do primeiro teste

Recomendação: dois. I-JEPA-Agro para época, índice, vigia e proveniência; e um conjunto com passos e ações para replay e rollout. Ver a [SPEC-010](specs/10-testes-e-roadmap.md).
