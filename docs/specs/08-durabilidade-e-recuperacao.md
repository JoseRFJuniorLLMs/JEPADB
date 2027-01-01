# SPEC-008 — Durabilidade e recuperação

**Estado:** escrita e testada. O log e as chaves estão em `jepa-wal`; a abertura do banco, o *checkpoint* e o `verify`, em `jepa-engine`.

## Objetivo

Dizer o que o banco promete quando responde "gravado", o que acontece em cada queda, e quando ele se recusa a abrir.

## Fonte de verdade

O **log** decide o que existe. Shards guardam os bytes, e um bloco que o log não nomeou não existe. Catálogo, índices e *checkpoints* são derivados: apagá-los custa tempo, nunca dado.

## O que fica na pasta do banco

```text
JEPADB                 identidade do banco e versão do formato
LOCK                   trava de um processo só
log/
  00000000000000000001.jpl ...   segmentos do log
  durable.jpd                    até onde um fsync já devolveu
  quarentena/                    caudas cortadas, guardadas
chaves/                uma chave por trajetória, em arquivos de 1.024
catalogo/              checkpoints do catálogo
shards/                blocos (SPEC-003)
```

## O log

### Segmento (formato 1)

Um arquivo que só cresce. Passou de `log.segment_max_bytes`, o próximo registro abre outro. Cabeçalho de 128 bytes, em little-endian:

| Desl. | Tipo | Campo |
|---|---|---|
| 0 | `[u8;4]` | `JPL1` |
| 4 | `u16` | versão, 1 |
| 6 | `u16` | header_len, 128 |
| 8 | `[u8;16]` | db_id |
| 24 | `u64` | número do segmento, a partir de 1 |
| 32 | `u64` | primeiro LSN |
| 40 | `u64` | bytes do segmento anterior; 0 no primeiro |
| 48 | `[u8;32]` | corrente até o registro anterior |
| 80 | `u64` | `hlc` da criação |
| 88 | | zeros, conferidos |
| 124 | `u32` | CRC32C dos bytes 0 a 123 |

O tamanho do anterior no cabeçalho do seguinte mostra, ao abrir, um segmento fechado que encurtou.

### Quadro

| Desl. | Tipo | Campo |
|---|---|---|
| 0 | `u32` | tamanho do corpo, até 16 MiB |
| 4 | `u32` | CRC32C de todo o resto |
| 8 | `u64` | LSN, sem falha, a partir de 1 |
| 16 | `u64` | `durable`: o último LSN que já estava no disco quando este foi escrito |
| 24 | `u64` | `hlc`: milissegundos nos 48 bits altos, contador nos 16 baixos; nunca recua |
| 32 | `u16` | tipo do evento |
| 34 | | zeros, conferidos |
| 40 | | corpo |

### Corrente

`c[n] = BLAKE3(c[n-1] ‖ quadro n)`, começando em `BLAKE3("jepadb.log.v1\0" ‖ db_id)`. O CRC vê o acidente. A corrente vê também quem trocou um registro antigo e refez o CRC: o cabeçalho de todos os segmentos seguintes deixa de bater. Guardada fora do banco, prova depois que nada até ali mudou.

### Cauda ilegível: cortar ou recusar

No fim do segmento aberto pode haver um quadro que não se lê. Ele é uma de duas coisas opostas:

- **Uma escrita que não acabou.** Ninguém recebeu confirmação. Recusar abrir seria parar o banco sem motivo.
- **Um registro confirmado que se estragou.** Cortar seria perder dado em silêncio e dar o mesmo LSN a outra coisa.

Exemplo: o registro 7 não confere, e o arquivo continua por mais 200 bytes.

| O que há | Resposta |
|---|---|
| `durable.jpd` diz que um `fsync` já tinha devolvido depois do 7 | **Recusa.** O 7 estava confirmado |
| Mais à frente há um registro 8 íntegro, com `durable = 7` ou mais | **Recusa.** O 8 é testemunha de que o 7 estava no disco |
| Há um registro 8 íntegro com `durable = 6` | **Corta.** Os dois estavam a caminho quando a energia caiu |
| Nada depois | **Corta**: a marca diz que o 7 não foi confirmado. Se o arquivo da marca sumiu, só corta um quadro que passa do fim do arquivo |

O pedaço cortado vai para `log/quarentena/` antes do corte.

#### A marca de durabilidade

`durable.jpd` diz até que byte do log um `fsync` já devolveu. Ela vai ao disco **antes da resposta**: `fsync` do log, marca, `fsync` da marca, resposta. Tudo o que foi respondido está coberto por ela.

Exemplo: o banco respondeu que gravou o registro 7, que é o último. Falta energia, e um bit dele se troca. Não há registro 8 que o denuncie. A marca diz que o 7 estava no disco, e a abertura recusa, com o arquivo e o byte.

São duas vagas em setores distantes, usadas uma de cada vez e numeradas. Se uma não se lê, ou não é a vizinha da outra, a abertura usa a que sobrou e devolve `unproven_after`: **até este LSN está tudo aqui; se algo confirmado depois dele se perdeu, não há como saber**. É o que acontece se a marca e o último registro se estragam juntos. Uma queda no meio da escrita da marca deixa o mesmo sinal, sem ter perdido nada, e por isso é aviso e não recusa.

**Custo medido.** A marca não muda de tamanho, e o `fsync` dela leva metade do tempo do `fsync` do log: 0,05 ms contra 0,10 ms (mediana de 2.000, três vezes, em um disco virtual `ext4` de nuvem). No `commit` inteiro, com o bloco, a diferença some no ruído: mediana de 0,38 e 0,43 ms com a marca, 0,34 e 0,42 ms sem. Em disco lento a proporção pode ser maior: meça com `cargo run --release -p jepa-engine --example medir -- /pasta`. Por isso não há modo sem ela.

Até 01/01/2027 a marca ia ao disco uma vez por segundo, e o exemplo acima era cortado com um aviso, contra o JEPA-0008-R2. A [crítica 2](../REVISOES.md#crítica-2--01012027) apontou.

### Ao reabrir: ler não é ter no disco

O processo pode ter morrido logo depois de um `fsync` que falhou. O Linux dá aquelas páginas por gravadas: quem reabre lê o registro inteiro da memória, sincroniza, recebe "sim", e nada foi ao disco ([falha de `fsync`](../REFERENCIAS.md#falha-de-fsync)). Se a energia faltar depois, o registro some, já confirmado.

Por isso a abertura **escreve de novo** tudo o que a marca não garante, e só então sincroniza e responde por ele. Pelo mesmo motivo sincroniza a pasta antes de listar o que há nela. Os dois casos foram achados pelo simulador.

## A escrita

A ordem está na [SPEC-001](01-arquitetura.md#ordem-exata-da-escrita). Há uma política só: **a resposta vem depois do `fsync`** dos blocos, do log e da marca, e cada um serve a todos os que esperam. As três políticas do texto inicial viraram esta ([P9](../DECISOES.md#divergências-registradas)).

## Catálogo e *checkpoint*

O catálogo é função só do log. De tempos em tempos ele é escrito em `catalogo/`, com o LSN e a corrente do log até ali. Ao abrir:

1. o *checkpoint* mais novo é conferido: *hash* dos bytes, e corrente igual à do log no mesmo LSN;
2. se não confere, tenta-se o anterior; sem nenhum, reaplica-se o log do começo;
3. o resto do log é reaplicado.

O *checkpoint* sai de um retrato imutável: gravar não para enquanto ele é escrito. No HeraclitusDB o índice mutável parava a gravação por até 30 s com 10 milhões de registros.

**Medido**, com 300 mil blocos de um passo, em 1.000 trajetórias, na mesma máquina de nuvem:

| O quê | Valor |
|---|---|
| Gravar o *checkpoint* | 132 ms, em outra linha de execução |
| A maior espera de um `commit` nesse tempo | 18 ms |
| Confirmar um grupo de 250 blocos, no começo e no fim | 8,8 ms e 9,6 ms (mediana) |
| Memória do catálogo, por bloco | 340 a 450 bytes |
| Abrir, com *checkpoint* e só com o log | 0,3 s e 1,4 s |
| `verify` inteiro | 2,8 s |

Comando: `cargo run --release -p jepa-engine --example escala -- /pasta 300000`. O catálogo inteiro mora na memória: um milhão de blocos pede perto de 450 MB.

## Chaves

Cada vaga de 96 bytes leva a trajetória, o estado, a chave (cifrada com a chave mestra, se houver) e um CRC. Chave nova entra no fim do arquivo. **Destruir** reescreve o arquivo de 1.024 chaves sem ela e o troca de uma vez só: uma queda no meio não leva as vizinhas. O arquivo antigo é coberto de zeros, o que não é garantia em SSD; com chave mestra, o que sobrar lá está cifrado.

A chave mestra fica **fora** da pasta do banco. Uma cópia da pasta sem ela não abre nenhum bloco cifrado. Uma cópia antiga da pasta **com** ela ainda traz as chaves que foram destruídas depois: apagar de verdade inclui as cópias ([D6](../DECISOES.md#d6-dado-pessoal)).

## Requisitos

- **JEPA-0008-R1** A resposta de sucesso DEVE vir depois do `fsync` dos blocos, do `fsync` do evento que os nomeia e do `fsync` da marca que o cobre, nesta ordem.
- **JEPA-0008-R2** Estrago em registro confirmado DEVE impedir a abertura, ou a leitura dele. NÃO DEVE ser cortado nem pulado. Se a marca de durabilidade também se estragou, a abertura DEVE dizer depois de que LSN não garante nada.
- **JEPA-0008-R3** Nenhuma queda PODE impedir o banco de abrir. Só o que nenhum `fsync` tinha devolvido DEVE ser cortado, com cópia guardada e aviso.
- **JEPA-0008-R4** Depois de um `fsync` que falhou, a instância NÃO DEVE aceitar escrita, mesmo que o seguinte responda que sim. As leituras continuam.
- **JEPA-0008-R5** Escrita que falha no meio DEVE ser desfeita. Se não der para desfazer, vale o R4.
- **JEPA-0008-R6** *Checkpoint* que não confere, ou que é de outra história, NÃO DEVE ser usado. Perder todos só custa tempo.
- **JEPA-0008-R7** O que a abertura mostra DEVE já estar garantido no disco.
- **JEPA-0008-R8** Exclusão interrompida por uma queda DEVE terminar na abertura seguinte.
- **JEPA-0008-R9** `verify` DEVE conferir log, catálogo, blocos e chaves sem escrever nada, e dizer o que está errado e onde.
- **JEPA-0008-R10** Nome novo de arquivo ou pasta DEVE ser garantido na pasta que o contém antes de qualquer confirmação que dependa dele.
- **JEPA-0008-R11** Um segundo processo NÃO DEVE conseguir abrir o banco.

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `log.segment_max_bytes` | 32 MiB | Tamanho de um arquivo do log; é o que se relê ao abrir |
| `catalog.checkpoint_every_events` | 10.000 | Eventos entre dois *checkpoints* |
| `catalog.checkpoints_kept` | 2 | O anterior serve se o último não conferir |

## Falhas

| Falha | Resposta |
|---|---|
| Disco cheio | `JEPA_E_DISK_FULL` no pedido; o pedaço escrito é desfeito, e a escrita volta quando houver espaço |
| `fsync` com erro | `JEPA_E_READ_ONLY` até reabrir |
| Segmento do log sumido, trocado ou encurtado | Não abre: `JEPA_E_CORRUPT`, com o arquivo |
| Bloco confirmado ausente ou estragado | O banco abre; o trecho fica indisponível e aparece na abertura e no `verify` |
| Chave mestra errada ou ausente | Não lê bloco cifrado: `JEPA_E_INVALID` |
| Chave de uma trajetória sumida | `JEPA_E_KEY_MISSING`. Só `JEPA_E_SHREDDED` quer dizer "foi destruída de propósito" |

## Critérios de aceitação

- Queda, erro e disco cheio em **cada** operação de disco, com queda outra vez na reabertura: o confirmado volta, o não confirmado some inteiro (cobre JEPA-0008-R1, JEPA-0008-R3, JEPA-0008-R5, JEPA-0008-R8 e JEPA-0008-R10).
- Cada bit do que foi confirmado, trocado um de cada vez, também no último registro e logo depois de uma queda de energia: a abertura ou a leitura recusa. Com a marca estragada junto, recusa ou avisa (cobre JEPA-0008-R2).
- `fsync` que falha uma vez e depois responde que sim (cobre JEPA-0008-R4).
- *Checkpoint* estragado, apagado, e de outro banco: o catálogo sai igual ao reaplicado do zero (cobre JEPA-0008-R6).
- O processo morre, o banco reabre, e só então falta a energia (cobre JEPA-0008-R7).
- `verify` em um banco com um defeito de cada tipo (cobre JEPA-0008-R9).
- Duas aberturas ao mesmo tempo (cobre JEPA-0008-R11).

## Fora do MVP

Raft, *object store* e escrita condicional exigem consenso, cerca entre nós e transferência de retrato, em especificação própria.

## Questões em aberto

- **Q1. Cortar o log antigo?** Recomendação: não. Um commit tem cerca de 130 bytes por bloco, e o log inteiro é o que prova que dado treinou que modelo.
