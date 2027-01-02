# O que o arquivo não faz sozinho: o plano, escrito antes de medir

A [comparação anterior](../arquivos/RESULTADO.md) mostrou que, para só ler vetor pronto, o arquivo ganha. Falta o que sobra para um banco fazer: gravar e treinar ao mesmo tempo, apagar no meio do treino, e trocar o modelo que gera os vetores (regra 4 da [SPEC-010](../../docs/specs/10-testes-e-roadmap.md)).

O concorrente é o script mais simples e honesto que achamos: [arquivos.py](arquivos.py), 78 linhas, um arquivo por trajetória, registros de tamanho fixo acrescentados no fim, uma pasta por modelo. Ele confirma no disco a cada 16 passos ou 200 ms, como o JEPADB.

**O que esperamos.** O script ganha em 1, nas duas contas: lê mais rápido, e o passo novo fica disponível na hora. O JEPADB segura o passo novo até o vigia julgar 2.048 passos da fonte, ou ela parar por 5 s. Em 2 e 3 esperamos empate no resultado, com esta diferença: no script, a garantia depende de quem o escreveu lembrar de cada caso. Se sair diferente, relatamos como sair.

## Comum a tudo

Passos de 256 × 384 em `f16`, 197 kB. Janelas de 16, lotes de 8 (25 MB). Uma base de 24 trajetórias de 100 passos, já liberada para o treino. Quem grava é um processo à parte, com uma linha de execução por fonte. O treino pede lotes sem parar e não faz mais nada: é o maior pedido possível. O JEPADB em claro, sem processo a mais no `DataLoader`, menos onde está dito.

Cada vetor leva marcado de que modelo, fonte e passo ele é. **Todo lote é conferido**: a janela é mesmo daquela fonte e daqueles passos, em ordem, sem registro pela metade. Três vezes cada; vale a mediana, com a menor e a maior.

## 1. Gravar e treinar ao mesmo tempo

Com 0, 4 e 16 fontes: 4 a 100 passos por segundo cada, 16 a 25, ou seja, 79 MB por segundo nos dois. O treino passa a ver o que é novo (`refresh`) uma vez por segundo, nos dois caminhos.

- **Lotes por segundo**, e quantos passos por segundo quem grava conseguiu.
- **Quanto um passo novo leva até poder ser sorteado**: do `append` até o banco, ou o tamanho do arquivo, dizer que ele vale. Um terceiro processo olha a cada 50 ms. Só com 4 fontes, porque a 25 passos por segundo a janela do vigia leva 82 s para encher.
- O mesmo com uma fonte que para depois de 200 passos.

## 2. Apagar no meio do treino

Com o treino correndo, outro processo apaga cinco trajetórias, uma a cada meio segundo. Com 0 e com 2 processos no `DataLoader`. JEPADB em claro e cifrado.

- Quanto a ordem leva para voltar.
- Quantos lotes com a trajetória apagada o treino ainda recebe **depois** de a ordem voltar.
- O maior intervalo entre dois lotes, e se o treino para com erro.
- Se os vetores dela ainda estão em algum arquivo da pasta, logo depois e 70 s depois.

O script, para isso, olha antes de cada janela se o arquivo ainda existe: um arquivo mapeado continua legível depois de apagado. Medimos também o script que esquece de olhar.

## 3. Trocar o modelo

Quatro fontes gravam com o modelo A, e passam para o B uma por segundo, como em uma atualização de verdade. Um treino de A e um de B correm do começo ao fim.

- Quantas janelas do modelo errado cada treino recebeu: no JEPADB, no script com uma pasta por modelo, e no script com uma pasta só, que é o descuido comum.
- Quanto tempo, da troca até o primeiro lote de B.
- O engano: uma fonte diz que usa B e manda vetores de A. Alguém percebe?

## O ensaio

Rodamos tudo uma vez antes, para ver se rodava, e vimos os números. As expectativas acima são de antes disso e ficaram como estavam. O ensaio mostrou um erro nosso: a documentação do cliente dizia que, depois de apagar, nenhum lote novo traz a trajetória. Os que já estavam a caminho trazem. A documentação foi corrigida, e a medida 2 diz quantos são.

## Limites, desde já

- Uma máquina, 4 núcleos, sem rede de verdade. Com quem grava em outra máquina, o script precisaria de um sistema de arquivos em rede, e a conta muda.
- O vigia existe para o treino não receber vetor estragado. O script não tem nada parecido, e aqui isso só aparece como espera, que é o custo dele. O que ele evita não é medido neste plano.
- `unlink` tira o nome do arquivo; os bytes ficam no disco até alguém escrever por cima. Não lemos o disco cru para conferir.
