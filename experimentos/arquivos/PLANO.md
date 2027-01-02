# Comparação com arquivos: o plano, escrito antes de medir

**Pergunta.** Para treinar um preditor em cima de um *encoder* congelado, quanto custa guardar os vetores e entregá-los ao treino pelo JEPADB, e quanto custa do jeito de hoje, em arquivos? O que se perde se quem grava morre no meio?

**O que esperamos.** Vetor guardado ganha de vídeo por muito, em qualquer formato, porque não roda o *encoder* de novo. Entre os formatos, ler direto da memória (`.npy` mapeado, HDF5) deve ganhar do JEPADB, que passa os dados por uma conexão de rede local e os confere. O JEPADB só se paga pelo que os arquivos não fazem. Se sair diferente, relatamos como sair.

## Os caminhos

Mesmos dados, mesma máquina, mesma precisão (`f16`), mesmas janelas pedidas.

| Caminho | Como |
|---|---|
| Vídeo | MP4 H.264, 224 × 224, um quadro-chave a cada 2, que é o que favorece ler do meio. A cada uso, decodifica os quadros da janela com PyAV e roda o *encoder*. Os dois saem medidos à parte |
| `.npy` | Um arquivo por trajetória, mapeado em memória |
| HDF5 | Um arquivo só, um conjunto contíguo por trajetória |
| WebDataset | `.tar` com uma janela por amostra, lido em sequência, com embaralhamento de 100 amostras. **Não é o mesmo sorteio:** cada passada entrega janelas fixas, sem repetir. Não há como pedir uma janela qualquer |
| Parquet | Uma linha por passo, grupos de 16 linhas, sem compressão nem dicionário, cada passo em bytes de tamanho fixo |
| JEPADB | `jepadb serve` na mesma máquina, pelo `jepadb.torch.Replay`, com sorteio uniforme. Cada bloco passa pela conferência de integridade. Em claro, e cifrado, que é o padrão dele |

Cada leitor de arquivo monta o lote inteiro direto na memória final, sem passar pelo `collate` padrão: é mais rápido do que o que se costuma escrever.

## Os dados

- **Grande:** 48 vídeos de 100 quadros, do mundo inventado do exemplo. *Encoder* do tamanho de um ViT-S/14: 12 camadas, 256 vetores de 384 números por quadro, 197 kB por passo. **Os pesos são sorteados, e não treinados:** o custo de rodar é o mesmo, e o conteúdo não muda a conta, porque ninguém comprime. Janelas de 16 passos, lotes de 8.
- **Pequeno:** 400 trajetórias de 200 passos, 36 vetores de 64 números, 4,6 kB por passo, ruído sorteado. Janelas de 4, lotes de 64. Aqui pesa o custo por janela, e não a banda. Sem vídeo.

## O que se mede

1. **Gerar:** decodificar e rodar o *encoder* uma vez em tudo. Vale igual para todos os caminhos que guardam vetor.
2. **Guardar:** do vetor na memória até tudo estar no disco (`fsync`), e quantos bytes ocupa. No JEPADB, à parte, a espera até o vigia liberar os passos para o treino.
3. **Ler:** janelas por segundo no `DataLoader`, com 0 e com 2 processos, com o arquivo já na memória do sistema (quente) e fora dela (frio). Três vezes cada; vale a mediana, com a menor e a maior. Conta só o regime: fora o começo, em que os processos sobem, e o fim, em que os lotes já estavam prontos. As leituras frias são curtas, para quase não reler o que elas mesmas trouxeram para a memória.
4. **A conta toda:** gerar + guardar + ler, conforme o número de passadas, e a partir de quantas guardar compensa.
5. **Conferir:** os lotes lidos são iguais, bit a bit, aos vetores gravados.
6. **Queda:** quem grava é morto com `kill -9` no meio. Das trajetórias que ele já tinha dado por gravadas, quantas se leem certas depois? Cada formato do jeito que se usa por padrão; HDF5 também com `flush` a cada trajetória.

## O que o ensaio mudou no plano

Antes de medir, rodamos com poucos dados só para ver se tudo rodava. Duas coisas mudaram:

- **Parquet** guardava cada passo como lista de `float16`. Ler uma janela saiu perto de 10 vezes mais lento do que em bytes de tamanho fixo. Ficou a forma rápida.
- **JEPADB** com uma fonte por vídeo nunca liberou os passos para o treino. O vigia só decide com 4 vetores por dimensão, tira no máximo 4 de cada passo, e com 384 dimensões isso pede uma fonte com 384 passos. Os vídeos têm 100. Agora todos vêm da mesma fonte. Quem grava fontes curtas esbarra nisso.

## Limites, desde já

- O vídeo é desenhado, simples e comprime muito: decodificar sai mais barato do que com filmagem. Isso favorece o vídeo.

- Só processador, 4 núcleos virtuais, um disco virtual. Com GPU, rodar o *encoder* custa muito menos, e a vantagem de guardar diminui. Por isso o decodificar e o *encoder* saem separados.
- Tudo cabe na memória. Um acervo maior que ela fica mais perto do frio.
- Um leitor por vez, sem rede de verdade no meio.
- A queda é do processo, e não da energia.
