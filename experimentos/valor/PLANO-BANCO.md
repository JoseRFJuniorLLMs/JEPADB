# Plano: o experimento de valor repetido por dentro do banco

Escrito em 02/01/2027, 00:52 UTC, **antes** de rodar. É o critério de saída da fase 3 da [SPEC-010](../../docs/specs/10-testes-e-roadmap.md): "o experimento da fase 0 repetido pelo banco dá o mesmo resultado".

**Não é uma segunda chance para a prioridade.** O [resultado](RESULTADO.md) já saiu, e a decisão continua a mesma. Aqui a pergunta é outra: o banco entrega o que gravou, sorteia como diz, e o treino que passa por ele termina igual ao que lê arquivo?

## O caminho

Para cada semente de 1 a 20, no cenário de referência:

1. O mesmo mundo inventado, com a mesma parte de treino. Só ela vai para o banco. O teste fica em arquivo.
2. Um `jepadb serve` novo. O cliente Python grava as trajetórias, cifradas, que é o padrão. Ninguém aprova nada à mão: a época passa pelo conjunto de referência, e os passos, pelo vigia.
3. Lê tudo de volta e compara com o arquivo, **bit a bit**.
4. Treina os braços A e C com o mesmo programa, o mesmo começo de rede e o mesmo número de lotes. Muda só de onde vêm os lotes: `db.replay(window=2, context=1, batch_size=64)`.
   - **Cada lote é comparado com o arquivo, bit a bit**: os dois latentes e a ação. Por isso treinar com um ou com o outro é a mesma conta.
   - **A:** política `uniform`.
   - **C:** política `jepadb`. A cada fase o treino mede o acervo inteiro e devolve surpresa e incerteza com `report`. A chance e o peso que o banco anuncia são comparados com a fórmula em Python, escrita à parte.
5. `verify` no fim.

## O que se espera

| O quê | Passa se |
|---|---|
| Latentes e ações, lidos e sorteados | Nenhum bit diferente |
| Chance anunciada em C contra a fórmula | Diferença relativa até 0,001 % |
| Erro de A pelo banco contra A pelo arquivo, na mesma semente | O intervalo de 95 % da diferença média inteiro dentro de ±0,5 % |
| Ganho de C contra A, os dois pelo banco | O intervalo de 95 % encosta no que já saiu: -0,2 % a +0,3 % |

De onde vem o ±0,5 %: no resultado que já existe, dois treinos uniformes que só mudam de semente diferem 0,4 % de uma semente para outra, e a média de 20 tem intervalo de ±0,2 %. Diferença maior que isso seria defeito nosso, e a ordem é parar e achar.

## O que já se sabe que não é idêntico

- O sorteio. O experimento tira 64 índices soltos; o banco divide o acervo em 64 faixas e tira um de cada, o que repete menos. A chance de cada janela é a mesma.
- A mistura de C: 50/30/20 no banco, e 32, 19 e 13 de 64 no experimento, que dá 50/29,7/20,3.
- O peso de C sai cru do banco. O treino divide pela média dos pesos da fase, para o passo de aprendizado ficar do tamanho do de A. O experimento dividia pela média exata.
- "Recentes" no banco são *commits* inteiros, e podem passar um pouco dos 20 %.
- O banco só entrega o que o vigia aprovou. Se ele segurar alguma fonte com ruído, isso é dito, com quantas foram.

## Desvios

- **02/01/2027, 00:56 UTC, no primeiro ensaio, antes de qualquer treino.** O plano dava uma fonte a cada trajetória, e o vigia não soltou 1 em 4 passos: 2.168 de 8.633, em trajetórias de 16 a 78 passos. Passo quase igual ao anterior não conta na amostra dele, então fonte curta pode nunca juntar o bastante, e espera para sempre. É o comportamento escrito na [SPEC-006](../../docs/specs/06-collapse-watchdog.md), e a saída que o cliente recomenda é juntar trajetórias curtas na mesma fonte. Passou a haver 20 robôs, e cada trajetória é de um deles. Com isso, em C, o teto por fonte é por robô, e não por trajetória como no primeiro experimento.
