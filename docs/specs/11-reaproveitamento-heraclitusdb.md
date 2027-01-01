# SPEC-011 — O que vem do HeraclitusDB

**Estado:** em uso. **Base examinada:** [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB), tag `v6.0.0` (commit `8ec526b3`), só leitura.

## Objetivo

O JEPADB é um banco separado, com o código escrito do zero ([H6](../DECISOES.md#histórico-da-arquitetura)). O HeraclitusDB entra como **experiência**: o desenho que funcionou, os defeitos que já custaram caro e o jeito de testar. Esta spec diz o que foi aproveitado, o que mudou no caminho e por quê.

A versão anterior desta spec mandava depender de cinco crates de lá. As medidas que ela trazia continuam valendo, e estão abaixo.

## Requisitos

- **JEPA-0011-R1** O JEPADB DEVE ter um só ponto de commit: o `append` no log, confirmado pelo `fsync`. Nada existe antes dele.
- **JEPA-0011-R2** O log DEVE ser próprio, em diretório do JEPADB, e NÃO DEVE abrir arquivo do HeraclitusDB.
- **JEPA-0011-R3** O bloco de tensor DEVE ir em arquivo, sincronizado **antes** do evento que o nomeia. O evento leva o endereço e o *hash*.
- **JEPA-0011-R4** O JEPADB NÃO DEVE gravar um evento por passo em modo contínuo: um evento de commit junta blocos de vários fluxos.
- **JEPA-0011-R5** Nenhuma crate DEVE depender de `heraclitus-*`, nem de código fora do crates.io. O `Cargo.lock` DEVE ser versionado.
- **JEPA-0011-R6** Nenhum arquivo de código do HeraclitusDB DEVE ser copiado. Ideia aproveitada é dita no comentário ou aqui.
- **JEPA-0011-R7** Cada lição da tabela abaixo DEVE ter um teste no JEPADB.

## O que foi aproveitado

| Lá | O que serve | Como ficou aqui |
|---|---|---|
| Log v6 (`heraclitus-log`, 31.409 linhas) | Registro com CRC32C e LSN; `fsync` partilhado entre escritores; segmentos; marca de durabilidade; cadeia de *hash* | `jepa-wal`. Sem compressão, sem árvore de provas, sem formatos antigos, porque os eventos são pequenos e o tensor fica fora |
| Regra da cauda (`rasgo.rs`, `duravel.rs`) | Separar escrita interrompida de bit estragado | `frame.rs`. Lá a dúvida se resolve procurando registros íntegros depois do rasgo. Aqui cada registro também diz até onde o disco já tinha confirmado, e a resposta fica exata com vários registros a caminho |
| Cifra por agente (`heraclitus-crypto`) | Destruir a chave é apagar o dado | `jepa-wal`, por trajetória. Lá é um arquivo por chave; aqui, 1.024 por arquivo |
| Vistas (`heraclitus-views`) | Estado derivado, reaplicável do zero, com *checkpoint* que só acelera | `jepa-catalog`, com retrato imutável |
| HNSW (`heraclitus-index-vector`) | Medida: 0,83 ms e recall@10 de 0,92 em 10 mil vetores | Fica para depois da fase 0. Começa com busca exata |
| Simulador (`mundo`, `heraclitus-sim`) | Disco, relógio e sorteio inventados, com semente | `jepa-testkit`. Lá a troca é por *feature* de compilação; aqui é por interface, e testa-se o mesmo binário que se entrega |
| Manifesto HRKM, *memtable*, camada fria | Publicar arquivo, `fsync`, trocar o ponteiro; cauda em RAM com teto em bytes; leitura por faixa | Desenho seguido em `jepa-types::io`, `jepa-ingest` e, depois, na camada fria |

**Não aproveitado:** grafo por *hash* (366 bytes de RAM por passo, e a sequência já está na ordem das linhas), índice de todo atributo, servidor com política e agentes, Raft, protocolo do cliente, exportação por DataFusion.

## Lições que custaram caro lá

| O que aconteceu | A regra aqui | Onde é cobrada |
|---|---|---|
| Um bit trocado no meio da cauda foi lido como escrita interrompida: a abertura apagou o que vinha depois e reusou os LSN | [JEPA-0008-R2](08-durabilidade-e-recuperacao.md) | `jepa-wal`, estrago em cada byte |
| Páginas que voltaram em zeros depois de falta de energia impediam de abrir, 1 vez em 200 | [JEPA-0008-R3](08-durabilidade-e-recuperacao.md) | `jepa-wal`, queda em cada operação |
| Disco cheio deixava um pedaço de registro; o seguinte era confirmado depois do lixo e ficava ilegível | [JEPA-0008-R5](08-durabilidade-e-recuperacao.md) | `jepa-wal`, escrita curta |
| `fsync` que falha e depois responde que sim, sem ter gravado | [JEPA-0008-R4](08-durabilidade-e-recuperacao.md) | `jepa-wal` |
| O *checkpoint* do índice parava a gravação por 11 a 30 s | Retrato imutável; o *checkpoint* lê sem trava | `jepa-engine`, medida de pausa |
| Uma gravação perto de 64 MB parava o *cluster* | Todo teto é conferido antes de gravar, e testado em teto − 1, teto e teto + 1 | `jepa-wal`, `jepa-format` |
| Registro de fora da busca depois de uma queda | A consulta completa o índice com o que veio depois dele ([JEPA-0001-R4](01-arquitetura.md)) | `jepa-index-vector` |
| Memória do índice perto de 1 GB por milhão de registros | O retrato guarda o endereço; o dado grande fica no log | `jepa-catalog`, medida de memória |
| Restaurar cópia deixava a chave legível a outras contas | Arquivo `0600`, pasta `0700`, desde a criação | `jepa-types` |

Três lições novas já saíram daqui, achadas pelo simulador antes do primeiro uso: a pasta recém-criada do log não era garantida no disco; um arquivo criado por um processo que morreu era usado sem garantir o nome; e reabrir depois de um `fsync` que falhou confirmava o que só estava na memória. Estão em [SPEC-008](08-durabilidade-e-recuperacao.md#ao-reabrir-ler-não-é-ter-no-disco).

## Limites medidos no HeraclitusDB

Um programa mediu as crates de lá ([fonte](contas/medida-heraclitus/src/main.rs), [saída](contas/resultado-medida-heraclitus.txt)), uma vez, em máquina virtual de 2 núcleos. **Use a razão entre as linhas, não o valor absoluto.** São medidas de lá, e não do JEPADB.

| Medida | Resultado | O que ela decidiu aqui |
|---|---|---|
| 16 passos de 512 KiB por lote, dentro dos eventos | 132 MB/s | Tensor não vai no log |
| Mesmos bytes em arquivo próprio, mais 1 evento por lote | 1.074 MB/s | Arquivo primeiro, evento depois |
| Só escrever e sincronizar o arquivo | 1.249 MB/s | Teto do disco naquela máquina |
| Evento de 400 bytes, confirmação durável | 7.576/s com 1 escritor; 41.269/s com 64 | Um `fsync` serve a vários |
| Cadeia de pais, 16 saltos | 4,6 µs; 366 bytes por passo | A sequência fica implícita |

**1.000 fluxos (5,24 GB/s) não cabem em um nó como o medido.** O caminho é repartir as fontes entre nós, ou reduzir passos, dimensão ou retenção.

## Por que bloco fora do evento não é escrita dupla

Escrita dupla é haver dois lugares que **decidem** o que existe e podem discordar. Aqui só o log decide. O arquivo é gravado antes, nunca muda, é identificado por *hash* e não é lido sem um evento que o nomeie. Se a máquina cair no meio, sobra lixo invisível, que a coleta apaga.

## Invariantes

- **I1.** O log só recebe acréscimo.
- **I2.** Apagar índices e catálogo custa tempo, nunca dado.

## Critérios de aceitação

- O CI recusa dependência `heraclitus-*` ou de fora do crates.io (cobre JEPA-0011-R5).
- Revisão de cada pull request contra o código de lá (cobre JEPA-0011-R6).
- Queda entre arquivo e evento: o bloco não aparece em nenhuma leitura (cobre JEPA-0011-R1, JEPA-0011-R2 e JEPA-0011-R3).
- Em uma hora a 10 passos por segundo, com commit a cada 200 ms, há no máximo 18.000 eventos de commit, seja qual for o número de fluxos (cobre JEPA-0011-R4).
- Cada linha da tabela de lições tem um teste (cobre JEPA-0011-R7).
