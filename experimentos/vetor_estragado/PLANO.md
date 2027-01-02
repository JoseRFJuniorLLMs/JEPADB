# Uma fonte passa a mandar vetor estragado: o plano, escrito antes de medir

**Estado: nada foi medido.** O plano é de 2 de janeiro de 2027. O projeto parou na versão 1, e esta é a primeira medida para quando ele voltar. No mesmo dia entraram no `main` duas mudanças que o plano ainda não leva em conta: a fonte curta chega ao treino (PR 7), e quem pede `include_unjudged` treina sem esperar o vigia. Reveja as expectativas antes de medir.

No [ao vivo](../ao_vivo/RESULTADO.md), um passo novo leva 16 s para entrar no treino pelo JEPADB, e 0,1 s por um script sobre arquivos. A espera existe para o vigia julgar o passo antes. **Ela se paga?** Quantos vetores estragados chegam ao treino em cada caminho, e quanto isso custa ao modelo?

## O que esperamos, lendo as regras do vigia

Pela [SPEC-006](../../docs/specs/06-collapse-watchdog.md), o vigia só tira do treino o que vai para `quarantined`. O que ele acha estranho vira `suspect`, e **`suspect` entra no treino**. O cliente nem fica sabendo: o lote não diz. Por isso esperamos que o JEPADB:

- barre o não finito, em qualquer fonte;
- barre o colapso quando ele atinge **todas** as fontes, depois de duas janelas;
- **deixe passar** quase tudo o que atinge uma fonte só: perceba, marque e entregue;
- não perceba ruído com a mesma estatística, nem cor trocada. O filtro simples também não.

Ou seja: **esperamos que um filtro simples de norma e variância, escrito por uma pessoa cuidadosa, empate ou ganhe do JEPADB em quase todos os casos de uma fonte só.** Se sair diferente, relatamos como sair.

## O mundo

O do [exemplo](../../python/examples/video_to_training.py): vídeos inventados de um agente que empurra uma bola, e um *encoder* I-JEPA pequeno, treinado neles e congelado. Cada passo são 36 vetores de 64 números.

Quatro câmeras, com 112 trajetórias de 128 passos cada uma, gravadas em rodízio: 57.344 passos, ou 7 janelas do vigia por câmera. Ele precisa das 4 primeiras para aprender como a câmera é. **Da metade da quinta janela em diante, a câmera manda vetor estragado.**

- **Uma câmera estraga:** 9 % de todos os passos.
- **As quatro estragam juntas,** como em uma atualização errada do *encoder*: 36 %.

## Os estragos

| Estrago | O que é | De onde viria |
|---|---|---|
| Não finito | 1 em 100 vetores vira NaN | Conta que estoura em 16 bits |
| Constante | Todo vetor é o mesmo | *Encoder* colapsado |
| Poucas direções | Os vetores vivem em 4 dimensões, com a mesma variância total | Colapso de dimensão |
| Escala | Tudo multiplicado por 3 | Normalização esquecida |
| Congelada | Repete o primeiro quadro da trajetória, e as ações seguem | Câmera travada |
| Cor trocada | O *encoder* recebe azul no lugar de vermelho | Biblioteca de imagem trocada |
| Ruído | Sorteio com a média e o desvio certos, por posição e dimensão | Memória errada; ninguém deveria ver |

## Os caminhos

| Caminho | O que faz |
|---|---|
| Sem filtro | O script sobre arquivos, que entrega tudo |
| Filtro simples | Aceita o passo se tudo é finito e se a norma média e o desvio entre os *patches* ficam a 4 desvios do que se viu em 512 cenas boas. Decide passo a passo, na hora |
| JEPADB | Como vem: época aprovada com as mesmas 512 cenas, sorteio uniforme |
| Sem a parte ruim | O teto: alguém tirou à mão o que estragou |

## O que se mede

1. **Quanto chega ao treino:** das janelas entregues, quantas têm algum passo estragado.
2. **Quanto do bom se perde:** passos bons que o caminho recusou.
3. **Se o vigia percebeu,** mesmo deixando passar: quantos passos ele marcou.
4. **O custo para o modelo:** o erro de um preditor do próximo estado, treinado com 800 lotes de 64 janelas de 4 passos, em 24 trajetórias boas que ele nunca viu. Cinco sementes de treino; em cada uma, todos os caminhos partem dos mesmos pesos. Vale a diferença para o teto, na média, com a menor e a maior.

Os treinos rodam quatro ao mesmo tempo: aqui a velocidade não conta.

## Limites, desde já

- Um mundo inventado, um *encoder*, uma semente de dados. Vale para o sentido da resposta, e não para o tamanho dela.
- O estrago começa de uma vez e fica. Estrago que vai e vem, ou que cresce devagar, não entra.
- O filtro simples foi escrito por quem conhece os estragos da lista. Uma pessoa de fora poderia esquecer um.
