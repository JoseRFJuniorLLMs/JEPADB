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

Com **1 milhão de blocos**, largado sem fechar e com o cache do disco vazio, abrir leva:

| Arquivos de blocos | Com *checkpoint* | Só com o log |
|---|---|---|
| 4 | 1,0 s | 5,8 s |
| 8.000 | 2,1 s | 6,9 s |

Com o bloco de referência, de 8 MB, um milhão deles são perto de 8.000 arquivos de 1 GB, e a abertura lê o começo e o fim de cada um. Aqui cada arquivo tem 512 KiB: em arquivo de 1 GB o sistema pode ler um pouco mais para achar o fim, e isso não foi medido.

Comando: `cargo run --release -p jepa-engine --example escala -- /pasta 300000`, e `1000000 8000` no fim para a segunda tabela. O catálogo inteiro mora na memória: um milhão de blocos pede perto de 450 MB.

## Chaves

Cada vaga de 96 bytes leva a trajetória, o estado, a chave (cifrada com a chave mestra, se houver) e um CRC. Chave nova entra no fim do arquivo. **Destruir** reescreve o arquivo de 1.024 chaves sem ela e o troca de uma vez só: uma queda no meio não leva as vizinhas. O arquivo antigo é coberto de zeros, o que não é garantia em SSD; com chave mestra, o que sobrar lá está cifrado. Nenhum outro passo deixa cópia para trás: reabrir regrava o último arquivo no mesmo lugar, e o que uma queda deixou pela metade é coberto de zeros antes de ser apagado.

A chave mestra fica **fora** da pasta do banco. Uma cópia da pasta sem ela não abre nenhum bloco cifrado. Uma cópia antiga da pasta **com** ela ainda traz as chaves que foram destruídas depois: apagar de verdade inclui as cópias ([D6](../DECISOES.md#d6-dado-pessoal)).

### O nome da trajetória

O nome que o cliente dá à trajetória, o endereço da mídia e o *hash* dela costumam dizer quem é a pessoa: "consulta da Ana", `ana.mp4`. Em fonte com pessoas os três vão ao log **cifrados**, em um evento só (`trajectory_sealed`), e por isso somem quando a chave some. Fonte declarada sem pessoas continua em claro.

- **A chave** é outra, derivada da chave da trajetória com BLAKE3. Os blocos e os nomes nunca usam a mesma.
- **Os bytes:** 12 de *nonce* sorteado, o texto com zeros até um múltiplo de 32, e 16 de etiqueta ChaCha20-Poly1305, presa ao banco e ao número da trajetória. O enchimento é para o tamanho, que fica no log depois de apagar, dizer menos.
- **Em claro, no mesmo evento:** o número, a fonte, a origem, e se há mídia, só o sim ou não.
- **A ordem:** a chave vai ao disco, o nome é cifrado, e só então o evento vai ao log. O catálogo recusa a transação que leve o nome em claro de uma fonte com pessoas.

**O catálogo continua saindo só do log.** Refazê-lo não pede chave nenhuma: ele guarda o nome cifrado, como está no log, e os *checkpoints* também. Por isso um *checkpoint* velho não entrega o nome de quem foi apagado, e o *hash* do catálogo é o mesmo com as chaves e sem elas. Abrir os nomes é um passo à parte, na abertura do banco, e o resultado fica só na memória.

**Sem a chave** (pasta `chaves` perdida, chave mestra errada ou esquecida) o banco abre, e isso não é estrago:

| O quê | Como fica |
|---|---|
| A trajetória | Aparece pelo número, com os passos e a saúde dela. Sem nome e sem mídia |
| O aviso | Na abertura, e em `trajectories_without_key` no `status` |
| Ler, treinar ou buscar nela | `JEPA_E_KEY_MISSING`, ou `JEPA_E_INVALID` se falta a chave mestra. O treino para, em vez de pular calado |
| Apagar pelo nome | Não acha, e a resposta diz que pode ser uma das que estão sem chave. Pelo número funciona |
| Gravar com o mesmo nome | Abre **outra** trajetória: não há como saber que o nome já existe |
| A chave voltou | Reabrir traz tudo. Se o nome ficou em duas, ele leva à mais nova, e a antiga segue pelo número |

Nome que não abre com a chave **certa** é estrago: a abertura avisa, e o `verify` diz qual.

**Medido** com um milhão de trajetórias, em 4 núcleos de 2,1 GHz divididos com outros programas (`cargo run --release -p jepa-engine --example medir_nomes -- /pasta 1000000`):

| | Em claro | Cifrado |
|---|---|---|
| Abrir pelo *checkpoint* | 0,7 s | 2,9 s |
| Abrir só pelo log | 1,1 s | 2,8 s |
| Memória do catálogo | 400 MB | 680 MB |
| Log | 119 MB | 168 MB |

## Apagar uma trajetória

Exemplo: uma pessoa filmada na "consulta 12" pede para sair. `jepadb erase PASTA --source sala --key "consulta 12" --person Ana`, ou a ordem `erase_trajectory` ([SPEC-009](09-api-e-integracao-ml.md)). Não há volta.

Um evento no log diz que ela foi apagada, quem mandou e quando. Depois do `fsync` dele a chave é destruída. Se a máquina cai entre os dois, a abertura seguinte destrói a chave; se o disco recusa, pedir de novo termina.

| Onde estava | Depois da resposta |
|---|---|
| Leitura, também por referência guardada de antes | `JEPA_E_SHREDDED` |
| Busca, e vetores na memória do índice e do vigia | Saem. O vigia solta os dele na ronda seguinte |
| Fila de gravação | Esvaziada, e quem grava recebe `JEPA_E_SHREDDED` |
| Treino em andamento | O lote seguinte já não a traz, e continua com o tamanho pedido |
| Nome, mídia e anotações no catálogo | Saem. Fica o número, que não se reusa |
| Nome e mídia no log e nos *checkpoints* já gravados, de fonte com pessoas | Ficam cifrados, sem chave que os abra |
| Chave, no disco | Não está em nenhum arquivo do banco |
| Bytes cifrados | Ficam no arquivo até a compactação, sem chave que os abra |
| Bytes em claro, de fonte declarada sem pessoas | Ficam até a compactação. A resposta diz quantos |

O servidor compacta sozinho: a cada 60 s, copia o que há de vivo nos arquivos com metade ou mais dos bytes mortos.

**O que a exclusão não apaga:**

- **O nome e o endereço da mídia, no log, se a fonte foi declarada sem pessoas.**
- O nome e o assunto da **fonte**, e as âncoras dos adaptadores: são do banco, e não de uma trajetória. Não ponha neles nada que diga quem é a pessoa.
- Que a trajetória existiu, quando foi gravada, e mais ou menos o tamanho do nome: de 32 em 32 bytes.
- As medidas por passo (surpresa, custo) e as decisões do vigia, no log. São números, sem conteúdo.
- O vídeo de origem. O banco só guarda o endereço dele.
- O que foi **imaginado** a partir dela. A resposta lista, e `with_imagined` apaga junto.
- Cópias da pasta feitas antes, **com** a pasta `chaves`. Cópia sem ela, com as chaves de hoje, não abre a trajetória.
- O que um modelo aprendeu com ela. O banco diz em que lotes ela foi entregue.

## Cópia de segurança

`jepadb backup PASTA DESTINO`, com o servidor no ar ou parado, ou a ordem `backup`. **A cópia é um banco inteiro: restaurar é abri-la**, no lugar onde está ou onde a pessoa a puser. Gravação, leitura, exclusão e compactação continuam enquanto ela é feita.

Ela tem o que estava confirmado perto do **fim** da cópia, e não do começo:

1. os blocos do retrato de agora, que é o grosso;
2. um retrato novo e as chaves, com a exclusão parada por esse instante;
3. os blocos que chegaram enquanto isso. O que foi apagado ou mudou de lugar vira zeros na cópia;
4. o log até o retrato novo, com os mesmos bytes e a mesma corrente, e um *checkpoint*;
5. o arquivo `JEPADB`, que diz que banco é aquele.

O último passo é o que torna a pasta um banco. Antes dele ela tem um arquivo `COPIA-INCOMPLETA` e se recusa a abrir: sem isso, abrir uma cópia que parou cedo criaria ali um banco vazio, e quem a restaurasse acharia que perdeu tudo. Copiar de novo para a mesma pasta recomeça do zero. Uma pasta com qualquer outra coisa dentro não é tocada.

- **Conferida na leitura.** Cada bloco e cada registro do log passa pelo mesmo *checksum* de sempre. Bloco que já estava estragado vai como está, e a resposta o lista: os outros se salvam.
- **Com o servidor parado, a pasta de origem não muda um byte**, nem o que a abertura consertaria. Serve para tirar o que se pode de um disco que está falhando, e também de um banco que ficou só de leitura.
- **Leva as chaves.** Sem chave mestra, quem tem a cópia lê tudo; com ela, a cópia precisa da mesma. Não leva a senha de acesso: o servidor cria outra.
- **O que for apagado depois continua na cópia.** Quem tem de apagar uma pessoa apaga também nas cópias, com o mesmo comando, ou as refaz.
- Enquanto ela dura, o espaço do que é apagado não volta.
- É sempre inteira. Cópia só do que mudou desde a última não existe ainda.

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
- **JEPA-0008-R12** Confirmada a exclusão de uma trajetória, leitura, busca, replay, troca de blocos e banco reaberto NÃO DEVEM devolver nada dela, e a chave dela NÃO DEVE estar em nenhum arquivo do banco.
- **JEPA-0008-R13** A exclusão DEVE registrar quem mandou e quando.
- **JEPA-0008-R14** A cópia de segurança DEVE abrir como um banco inteiro, com tudo o que estava confirmado quando ela começou e a mesma corrente do log, sem parar quem grava, apaga ou compacta. Bloco que já estava estragado DEVE ser listado.
- **JEPA-0008-R15** Cópia interrompida NÃO DEVE abrir, nem parecer um banco vazio. Repetir para a mesma pasta DEVE funcionar, e o banco copiado NÃO DEVE ser afetado.
- **JEPA-0008-R16** O que foi apagado antes de a cópia terminar de ler as chaves NÃO DEVE ter nela nem chave, nem bytes em claro.
- **JEPA-0008-R17** Em fonte não declarada sem pessoas, o nome da trajetória, o endereço e o *hash* da mídia NÃO DEVEM estar em claro em nenhum arquivo do banco, nem antes de apagar. Depois, nenhuma chave guardada DEVE abri-los.
- **JEPA-0008-R18** Falta de chave NÃO DEVE impedir a abertura, nem mudar o catálogo, nem ser dita como estrago. O banco DEVE dizer quantas trajetórias estão assim, e a chave devolvida DEVE trazer tudo de volta.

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
| Chave mestra errada ou ausente | O banco abre, sem os nomes cifrados. Não lê bloco cifrado: `JEPA_E_INVALID` |
| Chave de uma trajetória sumida | `JEPA_E_KEY_MISSING`. Só `JEPA_E_SHREDDED` quer dizer "foi destruída de propósito" |

## Critérios de aceitação

- Queda, erro e disco cheio em **cada** operação de disco, com queda outra vez na reabertura: o confirmado volta, o não confirmado some inteiro (cobre JEPA-0008-R1, JEPA-0008-R3, JEPA-0008-R5, JEPA-0008-R8 e JEPA-0008-R10).
- Cada bit do que foi confirmado, trocado um de cada vez, também no último registro e logo depois de uma queda de energia: a abertura ou a leitura recusa. Com a marca estragada junto, recusa ou avisa (cobre JEPA-0008-R2).
- `fsync` que falha uma vez e depois responde que sim (cobre JEPA-0008-R4).
- *Checkpoint* estragado, apagado, e de outro banco: o catálogo sai igual ao reaplicado do zero (cobre JEPA-0008-R6).
- O processo morre, o banco reabre, e só então falta a energia (cobre JEPA-0008-R7).
- `verify` em um banco com um defeito de cada tipo (cobre JEPA-0008-R9).
- Duas aberturas ao mesmo tempo (cobre JEPA-0008-R11).
- `crates/jepa-testkit/tests/exclusao.rs`: a trajetória sai por todo lado antes de apagar, e por nenhum depois: leitura, busca, replay, compactação, bytes no disco, banco reaberto com e sem *checkpoint*, e uma cópia antiga com as chaves de hoje. Com queda, erro e disco cheio em cada operação, ela está inteira ou não está (cobre JEPA-0008-R8 e JEPA-0008-R12).
- A ordem pelo servidor e pela linha de comando, com alguém ainda gravando (cobre JEPA-0008-R13).
- `crates/jepa-engine/tests/sorteado.rs`: criar, gravar, apagar, compactar, copiar, reabrir e cair, em ordem sorteada, e a cada passo o banco é comparado com um modelo simples na memória. 30 histórias de 80 passos a cada envio; 4.000 em 02/01/2027, com 31.418 quedas e 357.622 blocos, sem diferença (cobre JEPA-0008-R1, JEPA-0008-R3, JEPA-0008-R8 e JEPA-0008-R12).
- Queda, erro e disco cheio em cada operação da cópia: a origem continua inteira, e a cópia abre inteira ou se recusa; repetir funciona (cobre JEPA-0008-R15). Com a cópia parada no meio, apagar, compactar e gravar (cobre JEPA-0008-R14 e JEPA-0008-R16). No disco de verdade, oito cópias seguidas com três gravando e apagando (cobre JEPA-0008-R14).
- Leitura e busca que já tinham começado param na trajetória apagada, em claro ou cifrada, e os vetores dela saem da memória na hora (cobre JEPA-0008-R12).
- O nome e a mídia procurados byte a byte em todos os arquivos do banco, antes e depois de apagar, com queda e erro em cada operação de abrir e apagar; e o log de antes da exclusão relido com as chaves de depois (cobre JEPA-0008-R17). Em `crates/jepa-engine/tests/nomes.rs`, `crates/jepa-testkit/tests/exclusao.rs` e `crates/jepa-catalog/tests/regras.rs`.
- Banco aberto sem a pasta das chaves, com a chave mestra errada e sem ela, e depois com tudo de volta; pelo servidor também (cobre JEPA-0008-R18).

## Fora do MVP

Raft, *object store* e escrita condicional exigem consenso, cerca entre nós e transferência de retrato, em especificação própria.

## Questões em aberto

- **Q1. Cortar o log antigo?** Recomendação: não. Um commit tem cerca de 130 bytes por bloco, e o log inteiro é o que prova que dado treinou que modelo.
- **Q2. Cifrar no log o nome e o endereço da mídia?** Decidida: sim ([D9](../DECISOES.md#d9-nome-da-trajetória-cifrado)).
