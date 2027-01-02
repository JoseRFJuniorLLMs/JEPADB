# SPEC-009 — API e integração ML

## Ingestão
Lotes incluem schema version, model bundle/epoch, source/trajectory, step metadata, tensor descriptors/payloads, actions/masks/predictions/residuals opcionais, idempotency key e write concern. Rejeitar dimensão/dtype/epoch inválidos, NaN/Inf conforme policy, máscaras inválidas, referências quebradas e payload acima dos limites.

## Leitura
Retornos incluem payload/handle, epoch, bundle, provenance, codec metadata, reconstruction error, health state e snapshot version. Política de precisão explícita: exact_payload, reconstructed_within(tolerance) ou approximate_allowed(max_error). Nunca esconder quantização.

## Arrow Flight
Transporte, não formato de verdade. Mapear BF16, masks e patch grids explicitamente; usar extension/metadata quando Arrow não tiver tipo nativo. Batches entregam payload/handles, shapes/strides, IDs, ações/máscaras, sample probability, importance weight e flags de qualidade/reconstrução.

## PyTorch/JAX
PyTorch: IterableDataset, map-style quando índice estável, batch sampler para replay, pin_memory/prefetch e seed reproduzível. JAX: batches e device_put sem acoplar motor ao runtime. GPUDirect/zero-copy não são garantidos; dependem do backend/runtime e exigem fallback/benchmark.

## Segurança e compatibilidade
Autenticação/autorização antes de expor rede multiusuário. Embedded pode usar permissões do SO, mas rede não é confiável. Segredos não aparecem em logs. API e formato persistido têm versionamento independente.

---

# Detalhamento

**Estado:** rascunho; em implementação em `jepa-server` e `python/`.

## Para quem é

| Quem | O que faz com o banco | O que usa |
|---|---|---|
| Câmera, robô, simulador | Grava passos à medida que acontecem | `record` |
| Treinador de preditor ou modelo de mundo | Recebe lotes de janelas com peso, e devolve surpresa e incerteza | `replay`, `report` |
| Planejador | Busca cenas parecidas e lê o que veio depois | `search`, `read` |
| Operador | Confere, vê a situação, copia, apaga | linha de comando |

## Um serviço, uma porta

O servidor é um processo só, com uma porta [Arrow Flight](../REFERENCIAS.md#arrow) sobre gRPC. **Tensor vai em Arrow; ordem vai em JSON.** Assim qualquer cliente Flight lê os dados sem código nosso, e quem depura lê a ordem com os olhos.

| Chamada Flight | Para quê |
|---|---|
| `DoAction` | Ordens curtas: registrar época e modelo, abrir e fechar trajetória, situação, conferir, copiar, apagar, dizer quem treinou com um dado, mudar saúde |
| `DoPut` | Gravar passos; gravar anotações |
| `DoGet` | Ler passos, receber lotes de replay e buscar estados parecidos |

O primeiro campo de toda ordem é `"v": 1`, a versão da API. Ela não tem relação com a versão do formato em disco.

### As ordens

No `DoAction`, o nome da ordem é o tipo da ação, e o corpo é o JSON. No `DoPut` (no `cmd` do descritor) e no `DoGet` (no *ticket*), o nome vai no campo `"op"`. Campo desconhecido é erro: um nome digitado errado não passa calado. A senha vai em toda chamada, no cabeçalho `authorization: Bearer <senha>`.

| `DoAction` | Campos, além de `v` | Devolve |
|---|---|---|
| `register_epoch` | `name`, `context_encoder {weights_sha256, license, ema_of?}`, `target_encoder?`, `preprocess_sha256`, `dim`, `grid [linhas, colunas]`, `dtype` (`f16`, `bf16`, `f32`), `normalization?`, `tubelet?`, `metric?`, `lossy?` | `epoch`, `state`, `roles` |
| `approve_epoch` | `epoch`, `person`, `why` | A época. Uma pessoa responde por ela, sem conjunto de referência |
| `register_bundle` | `epoch`, `predictor_sha256?`, `critic_sha256?`, `action_schema_sha256?`, `runtime_sha256?`, `max_horizon?` | `bundle` |
| `open_trajectory` | `source`, `key`, `domain?`, `without_people?`, `origin?`, `imagined_from?`, `media?`, `media_sha256?` | `trajectory`, `writer_token`, `next_step`, `tracks` |
| `close_trajectory` | `trajectory`, `writer_token` | |
| `set_health` | `epoch`, `role?`, `trajectory`, `from`, `to`, `health`, `person`, `why` | |
| `erase_trajectory` | `trajectory`, ou `source` e `key`; `person`, `with_imagined?` | `erased`, `imagined_left`, `clear_bytes_left`. Não há volta: ver [SPEC-008](08-durabilidade-e-recuperacao.md#apagar-uma-trajetória) |
| `trained_on` | `trajectory`, ou `source` e `key`; `from?`, `to?` | `runs [{run, batches [[primeiro, depois do último], ...]}]`: os treinos que levaram a trajetória, e em que lotes. Vale pelo número também depois de apagada |
| `status`, `verify` | | Situação, e conferência completa |
| `backup` | `to`: o caminho inteiro de uma pasta nova, **na máquina do servidor** | `lsn`, `shards`, `blocks`, `bytes`, `damaged`. Volta quando a cópia está no disco: ver [SPEC-008](08-durabilidade-e-recuperacao.md#cópia-de-segurança) |

| `DoPut`, `op` | Campos | Colunas do lote | Resposta (`app_metadata`) |
|---|---|---|---|
| `check_epoch` | `epoch`, `role?` | As de um passo, sem ação | A época, e `check {passed, reasons, note}` |
| `append` | `trajectory`, `writer_token`, `epoch`, `role?`, `weights_sha256`, `bundle?`, `mark_non_finite_absent?` | As de um passo | `next_step`, `lsn`, a cada lote |
| `annotate` | `epoch`, `role?`, `bundle`, `horizon?`, `mask_policy?` | `trajectory` `UInt64`, `step_index` `UInt32`, e `surprise`, `uncertainty`, `gain`, `cost` em `Float32`. Nulo: não medido | `steps`, `lsn` |

| `DoGet`, `op` | Campos |
|---|---|
| `read` | `trajectory`, `epoch`, `role?`, `from`, `to?`, `patches?`, `precision?` |
| `replay` | `epoch`, `role?`, `window`, `context`, `batch_size`, `seed`, `first_batch?`, `stride?`, `batches?`, `lsn?`, `policy?`, `omega?`, `beta?`, `recent_windows?`, `signals? {bundle, horizon?, mask_policy?}`, `include_imagined?`, `include_unjudged?`, `media_only?`, `patches?`, `precision?`, `run?` |
| `search` | `epoch`, `role?`, `weights_sha256`, `vector`, `k?` (10), `horizon?` (16), `min_gap?`, `sources?`, `except_trajectories?`, `patches?` (**falso**), `signals? {bundle, horizon?, mask_policy?}`, `precision?`, `diagnostic?` |

`role` só é obrigatório em época com codificadores de contexto e alvo diferentes. Uma época nova só recebe passos depois de `check_epoch` ou `approve_epoch`.

### Gravar

Cada lote Arrow do `append` traz um ou mais passos seguidos:

| Coluna | Tipo Arrow | Nota |
|---|---|---|
| `step_index` | `UInt32` | Contínuo na trajetória |
| `ts_capture_us` | `Int64` | Relógio da fonte |
| `patches` | lista fixa de `num_patches × latent_dim` | `HalfFloat`, `Float32`, ou `UInt16` com a extensão `jepadb.bf16`. Nulo: buraco de captura |
| `absent` | lista fixa de `num_patches` `Boolean` | Opcional |
| `summary` | lista fixa de `latent_dim` | Opcional |
| `action_in` | lista fixa de `Float32` | A ação que **chegou** ao passo. Nula no passo 0 |
| `proprio` | lista fixa de `Float32` | Opcional |

A resposta diz até que passo está **confirmado no disco**. Quem perder a conexão pergunta até onde foi e reenvia o resto: reenviar um passo igual é aceito, e um diferente dá `JEPA_E_CONFLICT`.

`weights_sha256` é o *hash* dos pesos em uso **agora**. Vetor do modelo errado tem a mesma forma, e só assim o banco percebe e recusa, com `JEPA_E_SPACE_MISMATCH`.

O cliente pode mandar vários lotes sem esperar resposta: a [entrada](01-arquitetura.md) junta os passos em blocos e confirma muitos fluxos de uma vez. Com a fila cheia, o servidor segura a leitura do fluxo por `server.busy_wait_ms` e então responde `JEPA_E_BUSY`; o cliente espera o tempo sugerido e reenvia do último `next_step`.

Depois de o servidor reiniciar, a trajetória precisa ser aberta de novo antes de gravar: a resposta é `JEPA_E_NOT_FOUND`, e diz isso.

### Ler e receber lotes

O esquema de toda resposta traz estes metadados: `jepadb.api`, `jepadb.epoch`, `jepadb.role`, `jepadb.lsn` (o retrato), `jepadb.dtype`, `jepadb.dim`, `jepadb.grid`, `jepadb.action_dim`, `jepadb.proprio_dim`. O replay acrescenta `jepadb.table`, `jepadb.policy`, `jepadb.run`, `jepadb.windows`, `jepadb.window`, `jepadb.context` e `jepadb.batch_size`. O erro de reconstrução vem **por linha**, na coluna `err_rel_max`: o maior da leitura só se sabe no fim.

O `read` devolve as colunas do `append`, uma linha por passo. O buraco de captura vem nulo.

O `replay` devolve uma linha por janela:

| Coluna | Tipo Arrow |
|---|---|
| `batch` | `UInt64`. Um lote maior que uma mensagem, que leva perto de 16 MiB, chega em pedaços; junte as linhas do mesmo número até completar `batch_size` |
| `trajectory`, `first_step` | `UInt64`, `UInt32` |
| `probability`, `weight` | `Float64` |
| `ts_capture_us` | lista fixa de `janela` `Int64` |
| `patches` | lista fixa de `janela × num_patches × latent_dim`; vira `(linhas, janela, linhas da grade, colunas da grade, latent_dim)` sem copiar |
| `absent` | lista fixa de `janela × num_patches` `Boolean` |
| `summary` | lista fixa de `janela × latent_dim` |
| `action_in`, `has_action` | lista fixa de `janela × ação` `Float32`, e de `janela` `Boolean`. Só se houver ação |
| `proprio`, `has_proprio` | O mesmo para o estado do corpo |
| `err_rel_max` | `Float32` |

Com `media_only`, no lugar dos tensores vêm `media` e `media_sha256`, e nenhum latente.

**Repetir um treino:** guarde `jepadb.lsn` da primeira resposta e mande-o em `lsn`. A mesma semente dá os mesmos lotes, também depois de gravar mais dados e de reiniciar o servidor. Para repartir entre `n` processos, o de número `k` pede `first_batch: k, stride: n`. Os lotes são anotados no log **antes** de sair: se um trecho for para a quarentena, dá para saber que rodada treinou com ele.

**Trecho que sai no meio do treino.** Se um trecho vai para a quarentena ou é apagado enquanto os lotes saem, ele não vem mais a partir do lote seguinte. Os lotes continuam com `batch_size` linhas, sem linha vazia, e `probability` e `weight` passam a ser os da tabela sem ele. Retomar com o mesmo `lsn` dá os mesmos lotes, desde que nada mais tenha saído. `jepadb.table` e `jepadb.windows` são os do começo da resposta. Se não sobra nenhuma janela, o pedido termina em `JEPA_E_NOT_FOUND`.

**A política padrão é `uniform`**, porque nenhuma outra treinou melhor no [experimento de valor](../../experimentos/valor/RESULTADO.md). As outras são `uniform_by_trajectory`, `jepadb` e `surprise_only`.

Passo novo só entra no replay depois que o vigia o avalia. Uma fonte parada é avaliada com o que tem depois de 5 s.

### Buscar

O `search` recebe um vetor de resumo e devolve **uma linha por achado**, do mais parecido para o menos, com os passos que vieram depois dele ([SPEC-012](12-indices.md)):

| Coluna | Tipo Arrow |
|---|---|
| `trajectory`, `first_step` | `UInt64`, `UInt32`. O estado achado |
| `distance` | `Float64`. `1 - cosseno`, ou L2 ao quadrado, conforme `jepadb.metric` |
| `steps` | `UInt32`. Quantos passos da linha valem, a começar do achado |
| `stop` | Texto. Por que acabou: `horizon` (veio inteiro), `end` (não há mais passo bom), `gap` (buraco de captura), `unreadable` (o bloco não se leu, ou a trajetória foi apagada no meio da resposta, e `steps` é 0) |
| As de tensor do `replay` | Janela de `horizon + 1` passos: o achado e os seguintes. Depois de `steps` é enchimento, com `absent` todo verdadeiro |
| `surprise`, `uncertainty`, `gain`, `cost` | Lista fixa de `horizon + 1` `Float32`, só com `signals`. NaN: ninguém mediu. O custo de um crítico se anota com `horizon` 0 |

Os metadados dizem quanto confiar: `jepadb.complete` é `false` se algum bloco não se deixou ler para o índice, e pode faltar achado. Vêm também `jepadb.exact`, `jepadb.step_stride` (o índice guarda um passo a cada tantos), `jepadb.scanned`, `jepadb.admitted`, `jepadb.window` e `jepadb.lsn`.

- **`weights_sha256` é obrigatório** pela mesma razão da gravação: o vetor de outro modelo tem a mesma forma, e acharia vizinhos sem sentido.
- **Sem `min_gap`, vale o `horizon`**: dois achados da mesma trajetória não trazem o mesmo trecho.
- **Quem decide ao vivo** pede sem `patches`, e tira a própria trajetória com `except_trajectories`.
- Só aparece o que o vigia aprovou. `diagnostic` mostra o resto.
- Os achados precisam ter ação do mesmo tamanho. Com robôs diferentes na mesma época, filtre por `sources`.
- **A primeira busca depois de abrir o banco monta o índice**, e espera por isso. O `status` diz em `search` se ele está pronto, quantos vetores tem e o que não conseguiu ler. Quem não busca não gasta essa memória.

Precisão pedida:

| Pedido | Se o dado tem perda |
|---|---|
| `"exact"` (padrão) | Recusa com `JEPA_E_RECON_MISMATCH` |
| `{"within": 0.05}` | Entrega se o erro gravado couber; senão recusa |
| `"any"` | Entrega, e diz o erro |

No MVP todo bloco é `ABS`, e o erro é zero em relação ao `dtype` da época.

### Erros

O texto do erro começa pelo código, como `JEPA_E_BUSY: fila cheia, tente de novo em 50 ms`. O cliente compara o código, nunca o texto. Senha errada é `JEPA_E_AUTH`.

## Cliente Python

Pacote puro, `python/jepadb`, sobre `pyarrow` e `numpy`, com licença Apache 2.0. Não liga código Rust.

```python
import jepadb

db = jepadb.connect("dados/")                      # acha a porta e a senha na pasta; sobe o servidor se preciso
ep = db.epoch("ijepa.pt", license="CC-BY-NC-4.0", grid=(16, 16), dim=1024, dtype="f16",
              reference=encoder(cenas_variadas))   # o banco confere que o encoder não colapsou

with db.record(ep, source="cam04", media="cam04.mp4") as t:
    for z, a, ts in camera:                        # z: (256, 1024)
        t.append(z, action=a, ts=ts)               # ao sair do `with`, tudo está confirmado

db.settle()                                        # espera o vigia avaliar o que é novo
for lote in db.replay(ep, window=16, context=8, batch_size=32, seed=7):
    perda, surpresa, incerteza = treinar(lote.patches, lote.actions, lote.weight)
    db.report(lote, surprise=surpresa, uncertainty=incerteza)
```

**Gravar.** O `append` não espera o disco: junta os passos em mensagens de até 8 MiB, com até 4 sem resposta ao mesmo tempo, e é isso que limita a memória de quem grava. `t.confirmed` diz até onde está no disco, e `t.flush()` espera por tudo. Com `JEPA_E_BUSY`, conexão caída ou servidor reiniciado, o cliente espera e reenvia desde a última confirmação; só desiste, com erro, depois de 60 s sem avançar. Um erro no programa de quem grava não perde os passos já entregues: eles são confirmados, e a trajetória fica aberta para alguém continuar.

**Treinar.** Se a conexão cai no meio, o cliente pede de novo a partir do lote em que estava, com o mesmo `lsn`. Se o sorteio de depois não for o mesmo de antes, ele para com erro, e não troca a sequência calado.

**Buscar e apagar.** `db.search(ep, cena)` traz os estados parecidos e o que veio depois deles. `db.erase(source=..., key=..., person=...)` apaga uma trajetória para sempre: quando volta, nenhuma leitura ou busca a traz, e o servidor não a põe em mais nenhum lote. Os lotes que já estavam a caminho do treino ainda podem trazê-la.

**PyTorch.** `jepadb.torch.Replay` é um `IterableDataset` em que cada item já é um lote. O *worker* `k` de `n` pede os lotes `k`, `k + n`, ..., e o `DataLoader` os entrega na ordem dos números: **a sequência é a mesma com qualquer quantidade de processos**. Os processos nascem por `forkserver`: o gRPC não sobrevive ao `fork`, e uma conexão herdada assim é recusada com erro, em vez de travar.

**JAX.** Os lotes são `numpy`, e quem treina faz o `device_put`.

**Erros.** Tudo o que vem do banco é `jepadb.JepaError`, com o código em `code`.

**Sem cópia?** Do gRPC até o `numpy`, e dele até o PyTorch, a coluna é vista sem copiar quando o lote chega em uma mensagem só. As marcas de ausente se copiam, porque o Arrow guarda um bit por valor. Da memória para a GPU há uma cópia, com memória fixada se o PyTorch pedir. Nada disso é promessa: o teste mede e relata.

## Medido

Em 02/01/2027, cliente `pyarrow` e servidor na mesma máquina de 4 núcleos, sem TLS, blocos em claro, passo de 512 KiB, duas rodadas ([saída](contas/resultado-servidor.txt), [programa](../../experimentos/servidor/medir.py)):

| O quê | Medida | Meta da [SPEC-010](10-testes-e-roadmap.md) |
|---|---|---|
| Espera até o passo estar no disco, 20 robôs a 10 Hz (105 MB/s) por 60 s | 152 ms na mediana, 272 ms no p99, 398 ms na pior | até 400 ms no p99 |
| Um robô sem pausa | 272 e 288 MB/s | — |

Nada aqui passou por uma rede de verdade, e um minuto não é uma hora: a carga longa é medida no motor.

**Entrega de dados grandes**, recebida pelo `pyarrow`, em lotes de 8 janelas de 16 passos com os *patches* (67 MB), antes e depois de tirar as cópias do caminho ([saída](contas/resultado-entrega.txt)):

| | Antes | Depois | Meta: 80 % do `fio` |
|---|---|---|---|
| Em claro, disco frio | 744 MB/s | **1.610 MB/s** | 3.040 MB/s: **não cumprida**, 42 % do `fio` |
| Em claro, na memória do sistema | 800 MB/s | **1.910 MB/s** | 21.300 MB/s: fora do alcance de uma conexão TCP, que faz 4.800 |
| Cifrado, disco frio | 726 MB/s | **1.190 MB/s** | |
| Cifrado, na memória do sistema | 744 MB/s | **1.350 MB/s** | |

Metade do tempo era copiar e pedir memória nova. Hoje os *patches* vão do bloco lido direto para a mensagem, e a mensagem sai para a rede sem outra cópia; a memória é reusada dentro da resposta. O que falta já não é do banco: o `pyarrow` falando com ele mesmo, com um lote pronto e sem banco, faz de 2.050 a 2.500 MB/s. Passar disso pede mais de uma conexão, ou memória compartilhada para o cliente da mesma máquina.

## Segurança

O simples funciona sozinho, e o perigoso não abre sem querer.

- Ao criar o banco, o servidor sorteia uma senha de acesso e a grava em `dados/token`, que só o dono do processo lê. Enquanto está no ar, grava também `dados/endpoint`, uma linha com o endereço (`grpc://127.0.0.1:7432`; com certificado, `grpc+tls://`). O cliente na mesma máquina acha os dois pela pasta; ninguém digita nada.
- O servidor só escuta em `127.0.0.1`. Para escutar fora, exige certificado TLS; sem ele, não sobe.
- No MVP há **uma** senha, com acesso a tudo. Usuários e permissões ficam para a SPEC-015.

## Requisitos

- **JEPA-0009-R1** Tensor em BF16 DEVE sair como `UInt16` com a extensão `jepadb.bf16`, e NÃO DEVE sair como `HalfFloat`.
- **JEPA-0009-R2** A resposta de gravação DEVE vir depois de o dado estar no disco, e DEVE dizer até que passo.
- **JEPA-0009-R3** Reenviar um passo confirmado DEVE ser aceito se for igual, e recusado com `JEPA_E_CONFLICT` se for diferente.
- **JEPA-0009-R4** Com a fila cheia, o servidor DEVE responder `JEPA_E_BUSY` com o tempo sugerido, e o cliente DEVE esperar e reenviar. Nenhum dos dois PODE descartar em silêncio.
- **JEPA-0009-R5** Toda leitura DEVE trazer época, papel, LSN do retrato e, por linha, o erro de reconstrução, e DEVE recusar o que não couber na precisão pedida.
- **JEPA-0009-R6** Lote de replay DEVE trazer trajetória, primeiro passo, chance e peso de cada janela, e a identidade da política. A mesma semente, no mesmo LSN, DEVE dar os mesmos lotes.
- **JEPA-0009-R7** No modo de só mídia, a resposta NÃO DEVE trazer latente.
- **JEPA-0009-R8** Toda chamada DEVE apresentar a senha de acesso, também em `127.0.0.1`. Fora dele, o servidor NÃO DEVE subir sem TLS. A senha NÃO DEVE aparecer em registro nem em mensagem de erro.
- **JEPA-0009-R9** Versão de API desconhecida DEVE dar `JEPA_E_UNSUPPORTED`.
- **JEPA-0009-R10** Tamanho de mensagem, passos por pedido e chamadas ao mesmo tempo DEVEM ter teto. Cliente lento NÃO DEVE fazer a memória do servidor crescer sem limite.
- **JEPA-0009-R11** O cliente Python DEVE funcionar só com `pyarrow` e `numpy`; `torch` e `jax` são opcionais.
- **JEPA-0009-R12** O comando `verify` DEVE conferir log, catálogo, chaves e todos os blocos sem mudar nada no disco, nem o que a abertura consertaria, e DEVE sair com código diferente de zero se achar defeito.
- **JEPA-0009-R13** O cliente DEVE conhecer a época pelo *hash* do arquivo de pesos, e NÃO PODE registrar uma época só pelo nome.
- **JEPA-0009-R14** A busca DEVE recusar vetor de outro modelo, pelo *hash* dos pesos. A resposta DEVE dizer quantos passos de cada linha valem e por que o trecho acabou, e DEVE avisar quando pode faltar achado. Passo que não existe NÃO DEVE parecer dado.
- **JEPA-0009-R15** O comando `backup` DEVE copiar o banco no ar, pelo servidor, e parado, sem mudar nada na pasta de origem, e DEVE sair com código diferente de zero se a cópia não ficou pronta ou levou bloco estragado.

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `server.listen` | `127.0.0.1:7432` | Onde escutar |
| `server.max_message_bytes` | 64 MiB | Teto de uma mensagem; 128 passos de referência |
| `server.max_read_steps` | 65.536 | Passos em um pedido de leitura |
| `server.max_calls` | 64 | Chamadas ao mesmo tempo; acima disso, `JEPA_E_BUSY` |
| `server.busy_wait_ms` | 1.000 | Com a fila cheia, quanto segurar quem grava antes de responder `JEPA_E_BUSY` |
| `server.stream_buffer` | 2 lotes | Quanto o servidor prepara antes de o cliente ler |
| `server.read_threads` | o dobro dos núcleos, até 16 | Linhas de execução que leem um lote de treino. Parte do tempo delas é esperar o disco |
| `server.deliveries_per_record` | 64 | Lotes de treino sorteados e anotados no log de uma vez |
| `server.tables_kept` | 4 | Tabelas de sorteio guardadas entre um pedido e outro |
| `server.watchdog_pause_ms` | 500 | Descanso do vigia entre duas rondas |
| `server.compact_pause_s` | 60 | De quanto em quanto tempo devolver ao disco o que foi apagado |
| `server.compact_min_dead` | 0,5 | Parte morta a partir da qual um arquivo é copiado para poder sair |

Os da busca estão na [SPEC-012](12-indices.md).

## Falhas e recuperação

| Falha | Resposta |
|---|---|
| Conexão cai no meio da gravação | O que foi confirmado fica. O cliente pergunta até onde foi e reenvia o resto |
| Rede some sem avisar, ou o servidor congela | O cliente percebe em até 20 s, porque pergunta se o servidor está lá, e tenta de novo até o prazo de `record` |
| Gravação recusada com o cliente calado, à espera | O erro chega na hora, e não só quando vier outro passo |
| Servidor reinicia no meio do replay | O cliente pede de novo a partir do número do lote, com a mesma semente e o mesmo LSN |
| Cliente some sem fechar a trajetória | Ela continua aberta. Quem assumir recebe um número de escritor maior, e o antigo passa a ser recusado |
| Dois servidores na mesma pasta | O segundo não sobe: `JEPA_E_LOCKED` |

## Critérios de aceitação

- Ida e volta pelos três `dtype`, lida por um cliente Flight sem código nosso (cobre JEPA-0009-R1 e JEPA-0009-R11).
- Servidor derrubado durante a gravação: tudo o que foi respondido volta, e o reenvio não duplica (cobre JEPA-0009-R2 e JEPA-0009-R3).
- Com a fila pequena de propósito, todos os passos chegam e o cliente relata quanto esperou (cobre JEPA-0009-R4).
- Leitura e replay trazem os campos exigidos, e a mesma semente repete os lotes depois de reiniciar (cobre JEPA-0009-R5, JEPA-0009-R6 e JEPA-0009-R7).
- Sem senha, com senha errada, escutando fora sem TLS e com versão desconhecida, tudo é recusado, e a senha não está em nenhum registro (cobre JEPA-0009-R8 e JEPA-0009-R9).
- Cliente que pede um acervo inteiro e não lê: a memória do servidor fica no teto (cobre JEPA-0009-R10).
- Um bit trocado em cada tipo de arquivo faz o `verify` falhar e dizer onde (cobre JEPA-0009-R12).
- `backup` pela linha de comando, com o servidor no ar e sem ele; o banco some, e cada cópia ocupa o lugar dele. A que parou no meio se recusa (cobre JEPA-0009-R15).
- Dois arquivos de pesos diferentes com o mesmo nome dão épocas diferentes (cobre JEPA-0009-R13).
- Pela rede, a busca devolve os mesmos achados da conta direta em `f64`, com os passos seguintes iguais aos do `read`; vetor com os pesos de outro modelo é recusado; passo aprovado agora aparece na busca seguinte (cobre JEPA-0009-R14).

## Questões em aberto

- **Q1. Subir o servidor sozinho?** Quem treina num caderno não quer abrir outro terminal. Recomendação: `jepadb.connect("dados/")` sobe o servidor da pasta se ele não estiver no ar e o binário existir.
- **Q2. Vários treinadores na mesma tabela.** Cada um pede a sua parte pelo número do lote. Recomendação: começar assim, sem coordenação no servidor.
