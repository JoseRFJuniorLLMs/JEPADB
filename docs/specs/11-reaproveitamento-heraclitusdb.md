# SPEC-011 — Reaproveitamento do HeraclitusDB

**Estado:** rascunho | **Base examinada:** [HeraclitusDB](https://github.com/JoseRFJuniorLLMs/HeraclitusDB), tag `v6.0.0` (commit `8ec526b3`), só leitura.

## Objetivo

O JEPADB é um banco separado: produto, repositório, binário, formato e API próprios. Mesmo assim, usa o que o HeraclitusDB já tem pronto. Esta spec diz **o que usar, o que só estudar e o que deixar de lado**, com o motivo encontrado no código.

Regra de decisão: **reutiliza quando serve sem torcer o modelo do JEPA; escreve novo quando um limite medido impede.** Um único ponto de commit é obrigatório nos dois casos.

Método: leitura do código e um programa que mede as crates reais ([fonte](contas/medida-heraclitus/src/main.rs), [saída](contas/resultado-medida-heraclitus.txt)). Foi uma execução, em máquina virtual de 2 núcleos, sem rede e sem servidor. **Use a razão entre as linhas, não o valor absoluto.**

## Fora do escopo

Alterar o HeraclitusDB, avaliá-lo para outros usos, ou prometer compatibilidade de arquivo entre os dois produtos.

## Requisitos

- **JEPA-0011-R1** O JEPADB DEVE ter um só ponto de commit: o `append` no log. Nada existe antes dele.
- **JEPA-0011-R2** O log DEVE ser uma instância própria de `heraclitus-log` (motor v6), em diretório do JEPADB. NÃO DEVE abrir o diretório de um HeraclitusDB em uso.
- **JEPA-0011-R3** Bloco de tensor maior que `ingest.inline_max_bytes` (valor inicial 1 MiB) DEVE ir em arquivo próprio, sincronizado **antes** do evento que o nomeia. Bloco menor PODE ir dentro do evento.
- **JEPA-0011-R4** O JEPADB NÃO DEVE gravar um evento por passo em modo contínuo: um evento de commit junta blocos de vários fluxos.
- **JEPA-0011-R5** As crates DEVEM ser presas pela tag, por git, sem caminho local, e o `Cargo.lock` DEVE ser versionado.
- **JEPA-0011-R6** Todo uso de `heraclitus-*` DEVE ficar atrás de uma interface do JEPADB, em uma crate só por assunto (`jepa-wal`, `jepa-index-vector`, `jepa-storage`). Nenhum tipo `heraclitus_*` aparece em API pública ou formato de bloco.
- **JEPA-0011-R7** Um teste de contrato DEVE rodar a cada troca de versão e impedir a troca se falhar.
- **JEPA-0011-R8** As fases de 0 a 7 da [SPEC-010](10-testes-e-roadmap.md) DEVEM ser possíveis sem mudança no HeraclitusDB.

## Crate por crate

Linhas e testes são contagem direta no código (`#[test]`), e dão ideia do que seria refazer. Não estimamos prazo.

| Crate | Linhas / testes | Decisão | Motivo encontrado no código |
|---|---|---|---|
| `heraclitus-log` (v6) | 31.409 / 420 | **Dependência** | Faz o mais difícil: LSN, CRC32C, recuperação de cauda, `fsync` compartilhado entre escritores (`FsyncPolicy::Shared`), lote tudo-ou-nada (`append_lote`), trava de diretório, cifra e árvore de provas. `V6Log` é público e usa-se **sem o servidor**. Limites na seção seguinte |
| `heraclitus-core` | 8.658 / 76 | **Dependência** | Traz `Episode`, `EventId`, `Lsn`. Vem junto com o log |
| `heraclitus-views` | 1.312 / 21 | **Dependência** | `View` e `ViewRegistry`: reaplicação e *checkpoint* com CRC de estado derivado. Um registro próprio abre sobre qualquer log |
| `heraclitus-crypto` | 3.676 / 37 | **Dependência** | `KeyStore` cria, lê e destrói chave por nome. Usamos um nome por trajetória |
| `heraclitus-index-vector` | 2.828 / 34 | **Dependência, atrás de interface** | É HNSW próprio, com filtro dentro da busca (`RoaringBitmap`). Não sabe de época, mas **uma instância por época e papel** resolve sem mudar nada. Todo em RAM e em `f32` |
| `heraclitus-manifold` | 1.366 / 21 | Arrastada | Métrica do índice. Usamos só a componente euclidiana, com vetor normalizado |
| `heraclitus-gpu` | 1.281 / 17 | Arrastada | `wgpu` só entra com a *feature* `gpu`, desligada |
| `heraclitus-btree` | 3.571 / 29 | Arrastada pelo log | Candidata se o catálogo não couber em RAM. Não antes |
| Manifesto HRKM (`heraclitus-log/src/v6/manifest.rs`) | — | **Uso indireto; copiar o desenho** | Descreve segmentos do log por faixa de LSN, e só tem lugar para dois artefatos derivados. Não serve para shards. O padrão de publicar (arquivo, `fsync`, geração nova, ponteiro trocado) é o que seguimos |
| `heraclitus-memtable` | 429 / 8 | **Copiar o desenho** | Guarda `Episode` inteiro, com teto padrão de 64 MiB: 128 passos de referência. A ideia (cauda em RAM, teto em bytes, sair só depois de indexado) é certa; a unidade é errada |
| `heraclitus-index-graph` | 5.354 / 74 | **Não usar para transições** | Mapa de *hash* por evento, **não CSR**; medido em 366 bytes de RAM por passo. A sequência no tempo já está na ordem das linhas |
| `heraclitus-index-attr` | 4.922 / 46 | **Não usar** | Indexa todo atributo de todo evento. O catálogo do JEPADB tem tipos fixos |
| `heraclitus-proof` | 1.818 / 10 | **Dependência opcional**, no CLI | Conferidor independente, sem abrir a base. Serve para provar que dados treinaram um modelo |
| `heraclitus-tier` | 7.543 / 108 | **Copiar o desenho** | Camada fria de segmentos do log; arrasta Parquet. Aproveitar: chave por geração, leitura por faixa, escrita condicional. Usar a crate `object_store` direto |
| `heraclitus-analytics` e o Flight do servidor | 2.437 / 26 | **Não usar** | Exporta só `lsn, agent_id, kind, ts_hlc, content_len`: nem conteúdo nem vetor. Arrasta DataFusion. Usar `arrow-flight` direto |
| `heraclitus-client`, `-proto` | 948 / 28 | **Não usar** | Protocolo de outro produto |
| `heraclitus-server`, `-query`, `-pg`, `-http` | 31.509 no servidor | **Não usar** | Traz política, agentes, SOC. O JEPADB tem servidor próprio |
| `heraclitus-raft` | 6.660 / 45 | **Não usar agora** | Replica eventos, não os arquivos de tensor; entrada de até 64 MiB. Distribuição está fora do MVP |
| Cópia (`heraclitus-log/src/v6/copia.rs`) | — | **Usar para o log** | Copia com o banco gravando. Os shards são copiados pelo JEPADB, guiado pelo catálogo |
| `heraclitus-telemetry-health` | 2.353 / 30 | **Não usar** | É grafo de saúde de telemetria de segurança. Usar `tracing` e `metrics` |

Nada precisa ser **extraído para crate comum** agora: as que servem já são separadas.

## Limites medidos

| Medida | Resultado | Consequência |
|---|---|---|
| 16 passos de 512 KiB por lote, dentro dos eventos | 132 MB/s (101 com cifra, em segmento de 256 MiB) | ~25 fluxos de referência, sem folga |
| Mesmos bytes em arquivo próprio, mais 1 evento por lote | 1.074 MB/s | ~205 fluxos, sem folga |
| Só escrever e sincronizar o arquivo | 1.249 MB/s | Teto do disco nesta máquina |
| Evento de 400 bytes, confirmação durável | 7.576/s com 1 escritor; 41.269/s com 64 | Sobra para commits |
| HNSW, 1.024 dimensões, 10 mil vetores sintéticos | 459 inserções/s; 4.569 bytes de RAM por vetor; busca 0,83 ms; recall@10 0,92 | 32 GiB guardam ~7,5 milhões de cenas |
| Cadeia de pais, 16 saltos | 4,6 µs; 366 bytes por passo | Rápida, mas ~316 GB de RAM por dia em 1.000 fluxos |

Um fluxo de referência gera 5,24 MB/s ([contas](contas/resultado-dimensionamento.txt)). Não investigamos por que registro grande rende menos no log; a medida diz quanto custa, não a causa.

**1.000 fluxos (5,24 GB/s) não cabem em um nó como o medido.** O caminho é repartir as fontes entre nós, ou reduzir passos, dimensão ou retenção.

Outros limites lidos no código: registro de até 512 MiB (`format.rs`); com `GroupCommit` a confirmação não garante disco; o campo `embedding`, com cifra ligada, vira texto hexadecimal; o servidor de lá faz o *hash* de idempotência passando o conteúdo por JSON (16,4 ms por passo de 512 KiB, contra 0,14 ms direto). Por isso o campo `embedding` fica vazio, e a idempotência é do JEPADB.

## Por que bloco fora do evento não é escrita dupla

Escrita dupla é haver dois lugares que **decidem** o que existe e podem discordar. Aqui só o log decide. O arquivo é gravado antes, nunca muda, é identificado por *hash* e não é lido sem um evento que o nomeie. Se a máquina cair no meio, sobra lixo invisível, que a coleta apaga.

## Como prender a versão

```toml
[workspace.dependencies]
heraclitus-log = { git = "https://github.com/JoseRFJuniorLLMs/HeraclitusDB", tag = "v6.0.0" }
heraclitus-core = { git = "https://github.com/JoseRFJuniorLLMs/HeraclitusDB", tag = "v6.0.0" }
heraclitus-views = { git = "https://github.com/JoseRFJuniorLLMs/HeraclitusDB", tag = "v6.0.0" }
heraclitus-crypto = { git = "https://github.com/JoseRFJuniorLLMs/HeraclitusDB", tag = "v6.0.0" }
heraclitus-index-vector = { git = "https://github.com/JoseRFJuniorLLMs/HeraclitusDB", tag = "v6.0.0" }
```

Esse conjunto foi compilado assim em 2027-01-01: 106 crates na árvore, nove delas do HeraclitusDB (cinco diretas e quatro arrastadas).

**Quando o HeraclitusDB mudar:** nada acontece até alguém trocar a tag. A troca passa pelo teste de contrato: abrir um diretório gravado pela versão anterior, reaplicar, conferir o *hash* do catálogo, gravar lote, derrubar o processo e reabrir. Se o formato do log mudar sem leitura do antigo, a saída é exportar os eventos pela versão velha e regravar pela nova. Os shards não são afetados, porque o formato deles é nosso. Se um dia for preciso sair da dependência, só `jepa-wal` muda.

### Prova de encaixe

Um programa fora do repositório, com essas crates presas pela tag e **sem o servidor**, confirmou: lote atômico de dois eventos binários; recusa de uma segunda abertura do mesmo diretório; vista própria reaplicada depois de reabrir; dois índices, um por época, sem mistura; chave por trajetória criada, lida e destruída.

## API que precisa ficar estável lá

`V6Log::{open_with_keystore, append_lote, read, scan_capped, head, flush, descartar}`; `FsyncPolicy`; `Episode` e `EventKind::Custom`; os traços `View` e `EpisodeLog`; `ViewRegistry::{open, register, catch_up, checkpoint}`; `KeyStore::{open, get_or_create, get, shred}`; `VectorIndex::{new, apply, search_as_of, save_checkpoint, load_checkpoint}`.

## Pedidos ao HeraclitusDB

Nenhum bloqueia o JEPADB.

| Pedido | O quê | Sem ele |
|---|---|---|
| PH-1 | Declarar estável a lista acima, com aviso de mudança | Teste de contrato e tag presa |
| PH-2 | Investigar a vazão do v6 com registros grandes | Bloco em arquivo próprio |
| PH-3 | Índice vetorial com vetor em 2 bytes, ou guardado fora da RAM | ~4,5 KB por cena, até trocar de índice |
| PH-4 | Aceitar inserção em lote e construção paralela no HNSW | Indexar só keyframes |
| PH-5 | *Hash* de idempotência sobre os bytes, sem JSON | Idempotência própria |
| PH-6 | `KeyStore` com muitas chaves (hoje, um arquivo por nome) | Medir com 1 milhão antes de prometer |
| PH-7 | Cópia que aceite uma lista de arquivos externos | Cópia própria |

## Invariantes

- **I1.** O log só recebe `append`. O JEPADB nunca mexe nos arquivos dele.
- **I2.** Apagar índices e catálogo custa tempo, nunca dado.

## Falhas e recuperação

| Falha | Resposta |
|---|---|
| Queda entre arquivo e evento | Bytes sem dono são cortados ao abrir |
| `fsync` falha | O log para de aceitar escrita, e o JEPADB também para. Repetir o `fsync` não conserta |
| Evento aponta para bloco ausente ou com *hash* errado | Corrupção: o segmento fica indisponível e o erro aparece; nunca é pulado em silêncio |

## Critérios de aceitação

- Teste de contrato verde com a tag presa (cobre JEPA-0011-R2, JEPA-0011-R5, JEPA-0011-R7 e JEPA-0011-R8).
- Busca no repositório não acha `heraclitus_` fora das crates permitidas (cobre JEPA-0011-R6).
- Com queda forçada entre arquivo e evento, o bloco não aparece em nenhuma leitura (cobre JEPA-0011-R1 e JEPA-0011-R3).
- Em uma hora a 10 passos por segundo, com commit a cada 200 ms, há no máximo 18.000 eventos de commit, seja qual for o número de fluxos (cobre JEPA-0011-R4).

## Questões em aberto

- **Q1. 1 MiB é o limite certo para o bloco dentro do evento?** É palpite. Recomendação: medir 64 KiB, 256 KiB, 1 MiB e 4 MiB.
- **Q2. Licença.** Ligar estas crates leva a GPL 2.0 ao conjunto distribuído. Ver [DECISOES](../DECISOES.md#d1-licença).
