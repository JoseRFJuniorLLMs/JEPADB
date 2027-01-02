# Plano do segundo experimento de valor: PushT

Escrito em 01/01/2027, 23:55 UTC, **antes** de ter os dados na máquina e de rodar qualquer coisa com eles. Depois do resultado nada daqui muda: o que mudar vai em "Desvios", com a hora e o motivo.

**Estado: não terminou. Parado em 02/01/2027, 10:37 UTC, a pedido do dono, para fechar a versão 0.1.0.** Nenhum braço foi comparado, então não há resultado, nem a favor nem contra. O conjunto foi baixado uma vez, sem conta, às 01:07 UTC, conferido e preparado. Os cinco *encoders* pararam em 2.250 de 4.000 passos, com o andamento guardado.

**Para continuar**, com os quadros e o andamento na pasta (`quadros.npz` e `latentes/andamento0.npz` a `andamento4.npz`), um processo por parte:

```
for p in 0 1 2 3 4; do
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 \
    nohup python3 pusht.py encoder quadros.npz --saida latentes --partes $p > enc$p.log 2>&1 &
done; wait
python3 pusht.py validar quadros.npz latentes      # condições 1 e 2, antes de olhar qualquer braço
python3 pusht.py piloto latentes --saida resultados/pusht-piloto.jsonl
python3 pusht.py rodar latentes --saida resultados/pusht.jsonl
python3 pusht.py relatar resultados/pusht.jsonl
```

Em 4 núcleos, faltam perto de 20 minutos de *encoder* e, por conta e sem medir, umas 3 horas do resto. Todo passo continua de onde parou. Sem a pasta, `preparar` refaz os quadros a partir do conjunto, na versão anotada abaixo.

O programa está pronto e ensaiado do começo ao fim com dados de mentira:

```
python3 teste_pusht.py
python3 pusht.py preparar PASTA --saida quadros.npz --licenca mit --versao COMMIT
python3 pusht.py encoder quadros.npz --saida latentes/
python3 pusht.py validar quadros.npz latentes/
python3 pusht.py piloto latentes/ --saida resultados/pusht-piloto.jsonl
python3 pusht.py rodar latentes/ --saida resultados/pusht.jsonl
python3 pusht.py relatar resultados/pusht.jsonl
```

## Por que um segundo conjunto

No [primeiro experimento](RESULTADO.md) o mundo era inventado por nós, e escolher pelo erro empatou com sortear ao acaso. Mas ali nem o oráculo, que sabia onde estavam os contatos, ganhou. Pode ser que aquele mundo não tenha o que a prioridade precisa. Um conjunto que não fizemos responde melhor.

> Com o mesmo número de amostras, e com vídeo que não fizemos, treinar com a amostragem do JEPADB erra menos que treinar com amostragem uniforme?

## O conjunto

[`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht): 206 demonstrações de **pessoas** empurrando um bloco em T até um alvo, num **simulador 2D**. São 25.650 quadros de 96 × 96, a 10 por segundo, com a posição do empurrador e a ação (para onde ele deve ir). Vem do trabalho [Diffusion Policy](https://arxiv.org/abs/2303.04137).

**Não é um robô de verdade.** Não há ruído de câmera, atraso, luz que muda nem objeto que escorrega. Um ganho aqui ainda não é ganho em robótica.

**Licença.** A página do conjunto diz `mit`, lida em 01/01/2027 numa cópia guardada de 24/11/2026. A documentação do LanceDB diz Apache 2.0 para o mesmo conjunto. As duas permitem o uso; vale a da página de origem. O repositório do Diffusion Policy é MIT e não fala dos dados. Confere-se de novo ao baixar, e anota-se aqui a versão exata (o *commit* do conjunto). **Conferido em 02/01/2027, 01:06 UTC, na própria página e no `README.md` dela: `mit`**, sem cadastro nem aceite. Versão `7628202a2180972f291ba1bc6723834921e72c19`, na arrumação v3 do LeRobot. Somas SHA-256:

| Arquivo | Soma |
|---|---|
| `data/chunk-000/file-000.parquet` | `9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01` |
| `videos/observation.image/chunk-000/file-000.mp4` | `f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78` |

Os 25.650 quadros batem com a tabela: o círculo do empurrador está a 0,3 pixel de onde ela diz, na mediana, e a 1,2 em 99 % dos quadros. O bloco se mexe em 48 % das transições.

## Tarefa

Prever o latente do próximo quadro a partir do latente de agora e da ação, com *encoder* congelado.

**Encoder.** Nosso e pequeno, treinado do zero só com os quadros de **treino** de cada divisão, e congelado antes da comparação. Quadro de 96 × 96 em 6 × 6 *patches*, 32 números cada. Treino no estilo JEPA: a partir de metade dos *patches* do quadro de agora e da ação, prever o latente do quadro seguinte, com alvo por média móvel e termos de variância e covariância contra colapso. Um terceiro termo adivinha a ação a partir dos latentes de dois quadros seguidos. Assim não dependemos do peso de ninguém. Se um *encoder* público de licença permissiva puder ser baixado, ele entra como **segunda** rodada, relatada à parte, e não troca esta.

**Preditor.** O mesmo do primeiro experimento: três redes pequenas, perda L1, Adam, lote de 64, taxa que cai até zero. A discordância entre as três é a incerteza.

## O que torna a rodada válida

Conferido **antes** de olhar qualquer braço além do A. Se falhar, o resultado é "inconclusivo", e diz por quê:

1. O *encoder* passa no `check_epoch` do próprio JEPADB, nos quadros de teste.
2. Uma conta linear sobre o latente acha o empurrador a menos de 8 pixels (meio *patch*) de onde ele está, na mediana de teste. Se ele não vê nem isso, não há dinâmica para aprender.
3. O braço A erra ao menos 20 % menos que copiar o quadro atual, em 8 passos.

## Divisão e repetição

Cinco partes **por demonstração**: cada uma serve de teste uma vez, com o seu próprio *encoder*. Quatro sementes em cada, que mudam o começo das redes e o sorteio: 20 rodadas.

As quatro sementes de uma parte não são independentes. Por isso o intervalo de 95 % sai das **cinco médias por parte** (t de Student com 4 graus de liberdade), que é mais largo e mais honesto.

## Braços

Os mesmos do [primeiro plano](PLANO.md): A, B, **C**, D, E, e, fora da decisão, A+ e o juiz. O oráculo daqui é aproximado: metade do lote em transições nas quais o bloco se mexeu, vistas pela cor dele na imagem.

## Medidas

As mesmas: erro relativo em 1, 4 e 8 passos em toda a parte de teste, com média uniforme, e a média dos três; e o mesmo nos 10 % de transições em que o juiz mais erra. À parte, o erro só nas transições em que o bloco se mexeu.

## Piloto

Só na primeira divisão, com as sementes 9001 a 9003, que não entram no resultado. Ele não olha o teste: separa a segunda parte do treino e escolhe por ela:

- a taxa de aprendizado e o número de passadas pelo acervo, escolhidos pelo erro de **A**;
- ω e β de C, entre os mesmos seis pares do primeiro plano, escolhidos pelo erro de **C**.

Isso dá a C seis tentativas a mais que a A. É de propósito: se ele perder, não foi por falta de ajuste.

## Como ler o resultado

| Em PushT | O que se relata |
|---|---|
| C ganha ao menos 5 % na principal, com o intervalo todo acima de zero | **Ganho em um conjunto de dois.** A tabela da SPEC-010 pedia os dois, e o sintético não deu. A prioridade continua desligada até um terceiro conjunto, de robô de verdade |
| Menos que isso, e ao menos 10 % nas difíceis, com o intervalo todo acima de zero | Ganho só nas difíceis, em um conjunto de dois. Mesma consequência |
| Nenhum dos dois | **Não passou, em dois conjuntos.** A linha "parar" da SPEC-010 fica confirmada |
| Falhou alguma condição de validade | Inconclusivo. Não conta nem a favor nem contra |

A decisão é do dono.

**O que esperamos:** empate de novo. O acervo é pequeno (25 mil passos) e cada um é visto muitas vezes, então sobra pouco para a prioridade fazer. Se houver ganho, deve aparecer primeiro nas transições em que o bloco se mexe.

## O que este experimento não vai dizer

- Nada sobre acervo grande, onde a maior parte dos passos nunca é vista: é onde a prioridade teria mais chance.
- Nada sobre robô de verdade, nem sobre o sucesso numa tarefa: só erro de previsão.
- Nada sobre um *encoder* grande. O nosso é pequeno e aprendeu com poucos quadros.

## Desvios

- **02/01/2027, 00:01 UTC, ainda sem os dados.** Três mudanças feitas ao escrever o programa (`pusht.py`), com um conjunto falso nosso (`pusht_falso.py`):
  - O preditor usa só o quadro de agora, e não também o anterior, para ser o mesmo programa do primeiro experimento.
  - O *encoder* aprende prevendo o quadro **seguinte**, e não o pedaço escondido do mesmo quadro. Onde o empurrador está num pedaço escondido não se adivinha, e o *encoder* aprenderia a ignorá-lo.
  - O piloto escolhia pelo erro na parte de teste da primeira divisão, que também entra no resultado. Agora escolhe por uma parte separada do treino.
- **02/01/2027, 00:39 UTC, ainda sem os dados.** No conjunto falso, com 200 demonstrações, o *encoder* quase ignorava o empurrador, que ocupa 30 pixels de 9.216:
  - Entrou no treino dele o termo que adivinha a ação a partir de dois quadros, com peso 5. Ele usa a ação, que o preditor também vê, e nunca a posição. Em 1.200 passos de treino, a distância até o empurrador ficou em 4,8 pixels; com peso 1, em 6,7. Em 300 passos, era 9,8 sem o termo e 9,5 com peso 1.
  - A condição 2 pedia R² de 0,9. O R² depende de quanto o empurrador passeia em cada conjunto: saber só em que *patch* ele está já muda de nota conforme o conjunto. Em pixels, a condição quer dizer a mesma coisa em qualquer um.
