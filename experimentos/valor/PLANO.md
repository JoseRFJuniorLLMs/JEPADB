# Plano do experimento de valor, com dado sintético

Escrito e publicado **antes** de rodar a comparação, como manda a [SPEC-010](../../docs/specs/10-testes-e-roadmap.md). Depois do resultado, nada daqui muda: o que mudar vai em "Desvios", no fim, com a hora e o motivo.

## A pergunta

> Com o mesmo número de amostras, treinar com a amostragem do JEPADB erra menos que treinar com amostragem uniforme?

## O que este experimento pode e não pode dizer

O mundo é inventado por nós ([`world.rs`](../../crates/jepa-testkit/src/world.rs)), e foi inventado **com** aquilo que a prioridade promete achar: eventos raros, previsíveis e difíceis, no meio de passos fáceis e de ruído.

- Se a amostragem do JEPADB não ganhar aqui, não há motivo para esperar que ganhe num dado que não foi feito para ela.
- Se ganhar, ainda não prova nada sobre dado real. A tabela da SPEC-010 pede um segundo conjunto, e esse resultado sozinho não aprova as fases 4 a 6.

## O que já foi visto antes deste plano

Só o braço uniforme, na semente 9101, para escolher um programa de treino que aprende. Com perda quadrática ele mal passava de "copiar o passo anterior"; com perda L1, que é a do V-JEPA, o erro de 8 passos cai de 0,24 (cópia) para 0,14. Ficou L1. **Nenhum resultado dos outros braços foi olhado.**

## Tarefa

Prever `z[t+1]` a partir de `z[t]` e da ação, com *encoder* congelado. Grade de 4 × 4 *patches* de 16 números. O modelo é a média de 3 redes pequenas (duas camadas de 256), igual em todos os braços: a discordância entre as três é a incerteza. Adam, lote de 64, taxa de aprendizado que cai até zero.

Parte de teste: 20 % das **trajetórias**.

## Braços

| Braço | Amostragem |
|---|---|
| A | Uniforme por passo |
| B | Uniforme por trajetória |
| **C** | **JEPADB:** 50 % por prioridade, 30 % dos 20 % mais recentes, 20 % de todo o histórico, com peso de importância |
| D | C sem o peso |
| E | Só surpresa, sem mistura e sem peso |

C é o sorteio padrão da crate `jepa-replay` (ramo `replay-busca`, commit `f601dcf`), com as contas repetidas em `numpy`:

- prioridade `(min(v / teto, 1) + 0,01)^ω`, com `v = surpresa × incerteza` e `teto` no percentil 99 de `v`;
- na parte de prioridade, uma trajetória leva no máximo 4 vezes a fatia que teria na uniforme;
- peso `(1 / (N · q))^β`, com `q` a chance na mistura inteira, dividido pelo valor esperado para não mudar a taxa de aprendizado. Com 20 % de todo o histórico, nenhum peso passa de 5.

A tabela de prioridades é refeita 8 vezes, avaliando **todo** o acervo com o modelo do momento. Isso é a melhor informação possível, e custa caro: é de propósito a versão mais favorável a C. Se nem ela ganhar, as versões baratas também não.

Três braços a mais, que **não** entram na decisão:

- **A+**: uniforme, gastando em amostras extras a conta que C gasta reavaliando o acervo.
- **Oráculo**: metade do lote com contatos, que ele conhece por ter a resposta. Mostra se **alguma** prioridade poderia ajudar.
- **Juiz**: uniforme com outra semente. Só serve para escolher as transições difíceis sem favorecer ninguém.

## Medidas

- **Principal:** erro relativo de 1, 4 e 8 passos em toda a parte de teste, com média uniforme, e a média dos três. O modelo realimenta a própria previsão.
- **Transições difíceis:** o mesmo erro, começando nos 10 % de transições em que o juiz mais erra, fora das fontes com ruído.
- **Também relatadas:** só fontes sem ruído; só contatos; tempo total, com o de reavaliar à parte; e o erro de copiar o passo anterior.

**Ganho de C** = (erro do melhor entre A e B − erro de C) / erro do melhor. "Melhor" é o de menor média no cenário. Os braços são comparados em pares, na mesma semente, com intervalo de 95 % (t de Student). A semente muda o mundo, o *encoder*, a divisão, o começo das redes e o sorteio.

## Cenários

**Só o de referência decide.** Os outros mostram quando o resultado muda, e são relatados todos.

| Cenário | O que muda | Sementes |
|---|---|---|
| **referência** | 1.000 trajetórias de 16 a 128 passos, contato em perto de 5 % dos passos, ruído em 10 % das fontes, 4 épocas | 1 a 20 |
| contato_raro | contato em perto de 1 % | 1 a 10 |
| contato_comum | contato em perto de 11 % | 1 a 10 |
| sem_ruido | nenhuma fonte com ruído | 1 a 10 |
| muito_ruido | ruído em 30 % das fontes | 1 a 10 |
| orcamento_curto | 1 época | 1 a 10 |
| orcamento_longo | 16 épocas | 1 a 10 |
| acervo_cresce | o acervo cresce durante o treino, e tipos novos de objeto aparecem aos poucos | 1 a 10 |

## Piloto

Nas sementes 9001 a 9003, que não entram no resultado, no cenário de referência:

1. a taxa de aprendizado, entre 3e-4, 1e-3 e 3e-3, **pelo erro de A**. Vale para todos os braços;
2. `ω` entre 0,6 e 1,0 e `β` entre 0,4, 0,7 e 1,0, **pelo erro de C**: o melhor dos seis.

Assim cada lado entra com a sua melhor versão.

## Como ler o resultado

Pela tabela da SPEC-010, sem mudar os limites:

| No cenário de referência | O que se relata |
|---|---|
| C ganha ao menos 5 % na principal, e o intervalo fica todo acima de zero | Passou no sintético. Falta o conjunto real |
| Menos que isso, e ao menos 10 % nas difíceis, com o intervalo todo acima de zero | Passou só nas difíceis. Falta o conjunto real |
| Nenhum dos dois | **Não passou.** A linha "parar" da SPEC-010 passa a valer |

A decisão de seguir, mudar ou parar é do dono.

**O que esperamos**, para ficar registrado: que o peso de importância devolva a C quase o mesmo objetivo da uniforme, e que por isso o ganho na principal seja pequeno; e que as difíceis melhorem mais, sobretudo em D.

## Repetir

```bash
cargo build --release -p jepa-testkit
python3 -m pip install numpy jax
python3 experimentos/valor/experimento.py piloto --saida experimentos/valor/resultados/piloto.jsonl
python3 experimentos/valor/experimento.py rodar --cenario todos --saida experimentos/valor/resultados/bruto.jsonl
python3 experimentos/valor/experimento.py relatar experimentos/valor/resultados/bruto.jsonl
```

## Desvios

- **01/01/2027, 22:46 UTC, antes de qualquer resultado.** A primeira versão deste plano (commit `a6715ef`) usava 5 % de âncoras fixas e peso com teto de 10. Nesse meio tempo a crate `jepa-replay` ficou pronta com outra conta, e passamos a usar a dela, que é a do produto. O piloto da primeira versão foi parado no meio e apagado sem ser lido.

## Resultado do piloto

01/01/2027, 22:57 UTC, antes da comparação. Erro médio nas três sementes do piloto ([bruto](resultados/piloto.jsonl)):

| Taxa de aprendizado | Erro de A |
|---|---|
| 3e-4 | 0,1411 |
| 1e-3 | 0,1384 |
| **3e-3** | **0,1378** |

| Erro de C | β = 0,4 | β = 0,7 | β = 1,0 |
|---|---|---|---|
| ω = 0,6 | 0,1379 | 0,1382 | 0,1388 |
| **ω = 1,0** | **0,1378** | 0,1382 | 0,1392 |

Escolhido, e fixo daqui em diante: taxa 3e-3, ω = 1,0 e β = 0,4.
