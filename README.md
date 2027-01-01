<p align="center">
  <img src="docs/assets/jepadb-logo.png" alt="JEPADB, Joint-Embedding Predictive Database" width="420">
</p>

# JEPADB

**Joint-Embedding Predictive Database:** um banco para estados latentes, transições e memória de modelos de mundo.

> **Estado: só especificação. Não há código, teste do banco nem benchmark dele.** Todo número de desempenho é conta, medida de outra peça ou hipótese, e está dito qual.

## O que é

Modelos JEPA aprendem prevendo a **representação** de uma parte do dado, e não os pixels. Um sistema assim produz grades de vetores no tempo, ações, previsões e erros de previsão. Um banco vetorial comum só guarda vetores soltos.

O JEPADB guarda a **trajetória** inteira: estados, ações, resíduos e a versão do modelo que deu sentido aos números. E entrega janelas de treino já amostradas, com o peso que corrige o viés.

- **Serve para** treinar preditores e modelos de mundo com *encoder* congelado, recuperar trechos parecidos e vigiar produção.
- **Não serve para** guardar latentes enquanto o *encoder* ainda está treinando: eles envelhecem a cada passo. Nesse caso o banco só indica que mídia reler.

É um produto próprio, em Rust, com um único ponto de commit e sem PostgreSQL. Reaproveita cinco crates do [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB) (log, cifra, vistas, tipos e HNSW) e escreve o resto.

## Especificações

**Pronta** quer dizer aberta a crítica, e não aprovada. **Inicial** tem só o texto de partida, sem requisitos numerados.

| Spec | Assunto | Situação |
|---|---|---|
| [00](docs/specs/00-visao-e-principios.md) | Visão, escopo, glossário | pronta |
| [01](docs/specs/01-arquitetura.md) | Arquitetura e ordem de escrita | pronta |
| [02](docs/specs/02-workspace-e-crates.md) | Crates e dependências | pronta |
| [03](docs/specs/03-modelo-de-dados-e-formato.md) | Modelo de dados e formato | inicial |
| [04](docs/specs/04-codec-preditivo.md) | Codec e keyframes | inicial |
| [05](docs/specs/05-space-epoch.md) | Épocas e adaptadores | inicial |
| [06](docs/specs/06-collapse-watchdog.md) | Vigia de colapso | inicial |
| [07](docs/specs/07-active-replay-e-consultas.md) | Replay, transições e consultas | inicial |
| [08](docs/specs/08-durabilidade-e-recuperacao.md) | Durabilidade, catálogo, recuperação | inicial |
| [09](docs/specs/09-api-e-integracao-ml.md) | API, Flight, PyTorch e JAX | inicial |
| [10](docs/specs/10-testes-e-roadmap.md) | Experimento de valor, testes, plano | inicial |
| [11](docs/specs/11-reaproveitamento-heraclitusdb.md) | Reaproveitamento do HeraclitusDB | pronta |
| 12 | Índices vetorial e espaço-temporal | prevista |
| 13 | Rollouts e pares divergentes | prevista |
| 14 | Camadas, compactação, retenção, exclusão | prevista |
| 15 | Segurança, cifra, auditoria, operação | prevista |

Também: [decisões e perguntas em aberto](docs/DECISOES.md), [revisões recebidas](docs/REVISOES.md), [referências](docs/REFERENCIAS.md), [contas e simulações](docs/specs/contas/), [documentos históricos](docs/base/).

## Para quem vai revisar

Aponte pelo ID do requisito, por exemplo `JEPA-0001-R1`, dizendo o que falha e em que situação. O que mais precisa de crítica:

1. **A tese.** Guardar latentes só se paga com *encoder* congelado. Há caso importante fora disso?
2. **Um commit, com tensor fora do log** ([01](docs/specs/01-arquitetura.md), [11](docs/specs/11-reaproveitamento-heraclitusdb.md)). Há uma queda que deixe o catálogo apontando para dado ausente?
3. **As divergências P1 a P8** em [DECISOES](docs/DECISOES.md#divergências-registradas).
4. **A escolha de crates** da [11](docs/specs/11-reaproveitamento-heraclitusdb.md): alguma que deveria ser reescrita, ou o contrário?

## Como contribuir

Abra uma *issue* com o ID do requisito, ou um *pull request* em uma spec por vez. Número novo precisa de fonte ou de conta que se possa rodar. A licença ainda não foi escolhida: ver [D1](docs/DECISOES.md#d1-licença).

```bash
python3 docs/specs/contas/dimensionamento.py   # só Python padrão
python3 docs/specs/contas/simulacoes.py        # precisa de numpy
```
