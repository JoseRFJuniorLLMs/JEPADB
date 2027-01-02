# Resultado: pelo banco, o experimento dá o mesmo

O plano, escrito antes de rodar, está em [PLANO-BANCO.md](PLANO-BANCO.md). O bruto está em [resultados/banco.jsonl](resultados/banco.jsonl). Era o critério de saída da fase 3 da [SPEC-010](../../docs/specs/10-testes-e-roadmap.md).

**Passou.** Vinte mundos foram gravados no `jepadb`, lidos de volta e usados em treino. Nenhum bit saiu diferente, e o erro do modelo é o mesmo de quem treina lendo arquivo.

| O quê | Passa se | Saiu |
|---|---|---|
| Latentes e ações, lidos e sorteados | Nenhum bit diferente | 856.698 passos lidos e 104.904 lotes de 64 conferidos, todos iguais |
| Chance e peso anunciados contra a fórmula | Diferença até 0,001 % | 0,000007 % na pior |
| Erro de A, banco contra arquivo | Intervalo inteiro dentro de ±0,5 % | **-0,07 %** (-0,19 a +0,04) |
| Ganho de C contra A, pelo banco | Intervalo encosta em -0,2 a +0,3 % | **+0,01 %** (-0,37 a +0,38) |

O `verify` deu certo nas 20, e o vigia soltou todos os passos.

**A decisão sobre a prioridade não muda:** pelo banco ela também empata com o sorteio comum.

## Uma diferença, e de onde ela vem

Sem contar os passos com ruído, C ficou 0,57 % pior que A no arquivo (-0,85 a -0,28) e 1,76 % pior no banco (-2,46 a -1,07). Os intervalos não se encostam, e a ordem era parar e achar.

Vem do teto por fonte. No primeiro experimento cada trajetória era uma fonte, e uma trajetória com ruído recebia no máximo quatro vezes a fatia dela. No banco as trajetórias estão em 20 robôs, e o teto é por robô: uma trajetória ruim dentro de um robô bom passa. Rodamos de novo **só de arquivo**, sem banco, trocando apenas isso ([bruto](resultados/banco-teto.jsonl)):

| Ganho de C contra A, sem os passos com ruído | |
|---|---|
| Arquivo, teto por trajetória | -0,57 % (-0,85 a -0,28) |
| Arquivo, teto por robô | -1,85 % (-2,68 a -1,01) |
| Banco, teto por robô | -1,76 % (-2,46 a -1,07) |

O banco está certo. E fica uma lição para quem ligar a prioridade: **o teto protege de uma fonte ruim, e não de um trecho ruim dentro de uma fonte boa.**

## O que apareceu no caminho

- **Fonte curta espera para sempre.** Com uma fonte por trajetória, o vigia não soltou 1 em 4 passos. O desvio está no plano, e o aviso ao usuário ficou com quem cuida do vigia.
- **"Recentes" não escolhia nada em acervo pequeno.** O padrão é contar como recentes as últimas 100.000 janelas, e aqui há 42 mil. A ordem `replay` ganhou `recent_windows`.
- **Gravar trajetória curta uma por uma é lento:** 46 s para 800, com quatro execuções dividindo a máquina.

## O que isto não prova

O mundo é o mesmo, inventado por nós. Cliente e servidor estavam na mesma máquina. Nenhuma queda foi provocada durante estes treinos; as quedas têm os seus testes.

## Como rodar

```bash
cargo build --release -p jepa-server -p jepa-testkit
cd experimentos/valor
python3 pelo_banco.py rodar --saida resultados/banco.jsonl
python3 pelo_banco.py rodar --sem-banco --saida resultados/banco-teto.jsonl
python3 pelo_banco.py relatar resultados/banco.jsonl
```
