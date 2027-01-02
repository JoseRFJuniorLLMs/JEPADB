# O que o arquivo não faz sozinho: o que saiu

**O script sobre arquivos ganhou em duas das três medidas, e empatou na outra.** São 78 linhas ([arquivos.py](arquivos.py)). Era o que esperávamos no [plano](PLANO.md), escrito antes de medir.

| | Script sobre arquivos | JEPADB |
|---|---|---|
| Lotes por segundo, com 4 fontes gravando | **316** | 69 |
| Um passo novo pode ser sorteado depois de | **0,1 s** (pior, 0,2) | 16 s (pior, 22) |
| Apagar: lotes com a trajetória depois da ordem | 0 a 3 | 0 a 9 |
| Trocar o modelo: janelas do modelo errado | 0 | 0 |
| Primeiro lote do modelo novo | **0,2 s** | 22 s |

**A espera do JEPADB não é lentidão, é regra:** um passo só entra no treino depois de o vigia julgar 2.048 passos da fonte, ou de ela parar por 5 s. Aqui as fontes gravavam 100 passos por segundo. A 10 por segundo seriam 3 minutos e meio, pela conta, sem medir. É o preço de não treinar com vetor estragado; quanto esse filtro vale não foi medido.

**O que o JEPADB tem a mais aqui é não depender de alguém lembrar.** O script empata porque foi escrito com cuidado. Sem uma linha, a que olha se o arquivo ainda existe, o treino seguiu com as trajetórias apagadas até o fim da medida. Sem a pasta por modelo, metade das janelas veio do modelo errado. Nos dois casos sem nenhum erro na tela.

**Depois desta medida** entraram no `main` duas mudanças que ela não pega: a fonte curta chega ao treino (PR 7), e o treino pode pedir os passos que o vigia ainda não julgou (`include_unjudged`). As linhas do JEPADB sobre a espera precisam ser medidas de novo.

Medido em 2 de janeiro de 2027, no commit `82c5927`, 4 núcleos Xeon de 2,1 GHz, 15 GB. Medidas cruas em [resultados/bruto.jsonl](resultados/bruto.jsonl). Mediana, com a menor e a maior de três. Todo lote foi conferido: janela de uma fonte só, passos em ordem, nenhum pela metade, nos dois caminhos.

## 1. Gravar e treinar ao mesmo tempo

| Caminho | Fontes | Lotes por segundo | Espera mediana | Pior espera | Primeiro lote com passo novo |
|---|---|---|---|---|---|
| Arquivos | nenhuma | 317 (316 a 331) | | | |
| | 4, a 100 passos/s | 316 (281 a 322) | 0,10 s | 0,20 s | 1,0 s |
| | 16, a 25 passos/s | 324 (225 a 326) | 0,13 s | 0,29 s | 1,0 s |
| JEPADB | nenhuma | 76 (74 a 81) | | | |
| | 4, a 100 passos/s | 69 (68 a 71) | 16,1 s | 22,4 s | 23,2 s |
| | 16, a 25 passos/s | 70 (66 a 71) | não chegou em 12 s | | |

Nos dois, gravar 79 MB por segundo quase não atrasou o treino, e quem gravava manteve o ritmo pedido. O primeiro lote com passo novo dos arquivos sai em 1 s porque o treino olha o que é novo uma vez por segundo.

**Fonte que para.** Com 400 passos, o JEPADB os libera em 8,2 s na mediana, 9,8 na pior. Com 200, **nunca**: o vigia pede uma fonte com ao menos 384 passos nesta dimensão. O plano só tinha o caso de 200; o de 400 entrou depois de vermos isso. O script, parado em 200, deixa os 8 últimos passos na memória até a fonte fechar.

## 2. Apagar no meio do treino

| Caminho | Processos do `DataLoader` | A ordem volta em | Lotes com ela, depois | Até quando |
|---|---|---|---|---|
| Arquivos | 0 | 0,6 ms | 0 (0 a 1) | 7 ms |
| | 2 | 0,4 ms | 2 (0 a 3) | 26 ms |
| JEPADB | 0 | 2,4 ms | 1 (0 a 3) | 34 ms |
| | 2 | 8,2 ms | 4 (1 a 9) | 0,33 s |
| JEPADB cifrado | 0 | 6,6 ms | 1 (0 a 2) | 42 ms |
| | 2 | 11,1 ms | 4 (2 a 7) | 0,28 s |
| Arquivos, sem olhar se ainda existe | 0 | 0,7 ms | 237 (153 a 398) | o fim da medida, 3,5 s |

Os atrasados são lotes que já estavam a caminho. Em nenhum caso o treino parou.

**No disco**, 70 s depois: no JEPADB cifrado, que é o padrão, nenhum pedaço do vetor aparece nos arquivos, nem antes nem depois. **Em claro, os cinco continuavam lá**: eles só saem quando metade do arquivo onde estão já não serve. Nos arquivos, somem da pasta na hora; os bytes no disco cru não foram olhados.

## 3. Trocar o modelo

Somando as três vezes:

| Caminho | Treino | Janelas | Do modelo errado |
|---|---|---|---|
| Arquivos, uma pasta por modelo | A e B | 146.784 | 0 |
| JEPADB | A e B | 13.184 | 0 |
| Arquivos, uma pasta só | A e B | 138.976 | 69.479 |

**O engano, ninguém percebe.** Uma fonte disse que usava o modelo B e mandou vetores do A. No script, 37 % das janelas do treino de B vieram erradas; no JEPADB, 84 %, porque a fonte do engano foi uma das primeiras a ser liberada. Os dois modelos daqui dão vetores com a mesma estatística, de propósito. Se a norma ou a variedade fossem diferentes, o vigia talvez visse; não medimos.

## O que não deu certo no caminho

- **Um defeito do nosso cliente.** A fonte que fazia uma pausa deixava os últimos passos só na memória dela, até 8 MB, até o próximo passo ou o fechamento. Agora saem em 0,2 s, e há um teste.
- **A documentação do cliente prometia demais** sobre apagar: dizia que nenhum lote novo traz a trajetória, e calava sobre os bytes em claro. Corrigida.
- **A primeira rodada parou no meio**, com o limite de uso da conta. Recomeçamos do zero, já com a leitura e a gravação novas do servidor. O que tinha sido medido antes está em [resultados/gravar-antes.jsonl](resultados/gravar-antes.jsonl): com o servidor antigo, 31 lotes por segundo no lugar de 69.

## O que não dá para concluir

- Nada sobre quem grava em outra máquina: o script precisaria de uma pasta em rede.
- Nada sobre o que o vigia evita. A próxima medida justa é uma fonte que passa a mandar vetor estragado. O [plano](../vetor_estragado/PLANO.md) está escrito; falta medir.

## Repetir

Perto de 30 minutos e 6 GB de disco:

```
cargo build --release -p jepa-server
pip install './python[torch]'
python experimentos/ao_vivo/medir.py rodar --esperar --pasta /tmp/ao-vivo --saida bruto.jsonl
python experimentos/ao_vivo/medir.py relatar bruto.jsonl
```
