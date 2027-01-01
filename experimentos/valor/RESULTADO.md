# Resultado: escolher pelo erro não melhorou o treino

O plano, escrito antes de rodar, está em [PLANO.md](PLANO.md). O bruto está em [resultados/bruto.jsonl](resultados/bruto.jsonl).

**Não passou.** No cenário que decide, a escolha do JEPADB (braço C) terminou com o mesmo erro que o sorteio uniforme (braço A): ganho de **+0,0 %**, com intervalo de 95 % de **-0,2 % a +0,3 %**. O plano pedia ao menos 5 %. Nas transições difíceis também deu +0,0 % (-0,3 % a +0,4 %), e o plano pedia ao menos 10 %.

Pela tabela da [SPEC-010](../../docs/specs/10-testes-e-roadmap.md), a linha que vale é a de **parar** prioridade, grafo, índice aproximado e codec. Quem decide é o dono do projeto.

## Cenário de referência

20 sementes, 1.000 trajetórias por semente, 42.035 transições de treino em média, contato em 5,4 % delas, 2.623 lotes de 64 em média. Erro menor é melhor. Ganho é contra A, na mesma semente.

| Braço | 1 passo | 4 passos | 8 passos | Média | Ganho na principal | Ganho nas difíceis |
|---|---|---|---|---|---|---|
| Copiar o passo atual | 0,1016 | 0,2096 | 0,2976 | 0,2029 | | |
| A, uniforme | 0,0847 | 0,1485 | 0,1955 | 0,1429 | referência | referência |
| B, uniforme por trajetória | 0,0847 | 0,1485 | 0,1956 | 0,1429 | -0,0 % (-0,2 a +0,1) | +0,0 % (-0,3 a +0,3) |
| **C, JEPADB** | 0,0846 | 0,1484 | 0,1956 | 0,1428 | **+0,0 % (-0,2 a +0,3)** | **+0,0 % (-0,3 a +0,4)** |
| D, JEPADB sem o peso | 0,0835 | 0,1473 | 0,1956 | 0,1421 | +0,5 % (-0,1 a +1,1) | -1,1 % (-1,8 a -0,4) |
| E, só surpresa | 0,0810 | 0,1565 | 0,2164 | 0,1513 | -5,9 % (-7,7 a -4,2) | -17,4 % (-20,5 a -14,3) |
| **A+, uniforme com a conta de C** | 0,0829 | 0,1426 | 0,1868 | 0,1374 | **+3,8 % (+3,7 a +4,0)** | **+6,3 % (+5,9 a +6,7)** |
| Oráculo, que sabe onde há contato | 0,0866 | 0,1551 | 0,2073 | 0,1497 | -4,8 % (-5,2 a -4,4) | -6,3 % (-6,8 a -5,8) |

## O que isso ensina

1. **A conta de reavaliar o acervo rende mais se for gasta treinando.** A+ sorteia ao acaso e usa em treino o que C gasta medindo erro. Ganhou 3,8 %. A conta foi em operações: medir o erro custa só a ida, um terço de um passo de treino, e isso deu a A+ 67 % mais lotes (4.370 contra 2.623). Pelo relógio desta rodada a reavaliação custou menos, perto de 31 % do treino de cada braço, então a vantagem de A+ aqui é um teto.
2. **Só surpresa piora**, e muito: -5,9 %. O modelo passa a estudar ruído. Isso confirma o aviso da [SPEC-007](../../docs/specs/07-active-replay.md) contra usar o erro sozinho.
3. **O sinal do JEPADB separa bem o ruído**: D não desaba como E. Mas separar ruído só evita o estrago, não traz ganho.

## O que este resultado não prova

- **O mundo é nosso, e pode não ter o que o replay precisa.** Nem o oráculo, que sabe onde está o contato, ganhou. Então, aqui, nenhuma escolha por dificuldade parece ter espaço para ajudar, e um mundo assim não consegue mostrar um ganho que exista em outro lugar.
- **Não há dado real.** O PushT, previsto na SPEC-010, não foi usado: a rede da máquina em que rodamos recusa o endereço dele. O [plano](PLANO-PUSHT.md) já está escrito.
- O modelo é pequeno (três redes densas), os latentes têm tamanho reduzido, e o treino é curto.
- O experimento usa a mesma conta da crate `jepa-replay`, reescrita em Python. Não passou pelo banco.
- Nada aqui mede o resto do JEPADB: guardar latentes com versão, recuperar depois de queda, recusar mistura de épocas, entregar janelas depressa.

## Os outros sete cenários

Rodando. Eles mostram onde o resultado muda, e não mudam a decisão, que o plano deixou só com o cenário de referência. Entram aqui quando terminarem, todos, com qualquer resultado.

## Como foi rodado

- Commit `db2f614`, Xeon de 2,1 GHz com 4 núcleos, Python 3.13.18, NumPy 2.5.3, JAX 0.12.2, só processador.
- Sementes 1 a 20. As do piloto (9001 a 9003) ficaram de fora.
- Comando: `python3 experimentos/valor/experimento.py rodar --cenario todos --saida experimentos/valor/resultados/bruto.jsonl`.
- **Os tempos dentro do bruto não servem para comparar custo:** quatro execuções dividiam a máquina com outras tarefas. O custo da reavaliação, em contas, não depende disso: é o que A+ recebe a mais de treino.
