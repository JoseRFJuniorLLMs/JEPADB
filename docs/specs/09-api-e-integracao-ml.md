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
| Operador | Confere, vê a situação, corrige saúde | linha de comando |

## Um serviço, uma porta

O servidor é um processo só, com uma porta [Arrow Flight](../REFERENCIAS.md#arrow) sobre gRPC. **Tensor vai em Arrow; ordem vai em JSON.** Assim qualquer cliente Flight lê os dados sem código nosso, e quem depura lê a ordem com os olhos.

| Chamada Flight | Para quê |
|---|---|
| `DoAction` | Ordens curtas: registrar época e modelo, abrir e fechar trajetória, situação, conferir, mudar saúde |
| `DoPut` | Gravar passos; gravar anotações |
| `DoGet` | Ler passos, receber lotes de replay, buscar |

O primeiro campo de toda ordem é `"v": 1`, a versão da API. Ela não tem relação com a versão do formato em disco.

### Gravar

O `DoPut` de passos abre com a trajetória e o número do escritor. Cada lote Arrow traz um ou mais passos seguidos:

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

### Ler e receber lotes

Toda resposta traz, nos metadados do esquema, a época, o papel, o LSN do retrato e o maior erro de reconstrução. Um lote de replay traz uma linha por janela: os passos, as ações, a trajetória, o primeiro passo, a chance de sorteio (`probability`) e o peso (`weight`).

Precisão pedida:

| Pedido | Se o dado tem perda |
|---|---|
| `exact` (padrão) | Recusa com `JEPA_E_RECON_MISMATCH` |
| `within: 0.05` | Entrega se o erro gravado couber; senão recusa |
| `any` | Entrega, e diz o erro |

No MVP todo bloco é `ABS`, e o erro é zero em relação ao `dtype` da época.

### Erros

O texto do erro começa pelo código, como `JEPA_E_BUSY: fila cheia, tente de novo em 50 ms`. O cliente compara o código, nunca o texto.

## Cliente Python

Pacote puro, `python/jepadb`, sobre `pyarrow` e `numpy`. Não liga código Rust.

```python
import jepadb

db = jepadb.connect("dados/")                      # mesma máquina: acha a porta e a senha na pasta
ep = db.epoch(encoder="ijepa.pt", license="CC-BY-NC-4.0", grid=(16, 16), dim=1024, dtype="f16")

with db.record(ep, source="cam04", media="cam04.mp4") as t:
    for z, a, ts in camera:                        # z: (256, 1024)
        t.append(z, action=a, ts=ts)               # ao sair do `with`, tudo está confirmado

for lote in db.replay(ep, window=16, context=8, batch_size=32, seed=7):
    perda, surpresa, incerteza = treinar(lote.patches, lote.actions, lote.weight)
    db.report(lote, surprise=surpresa, uncertainty=incerteza)
```

PyTorch: `jepadb.torch.Replay` é um `IterableDataset`, com um pedaço da sequência para cada *worker* e a mesma sequência para a mesma semente. JAX: os lotes são `numpy`, e quem treina faz o `device_put`.

**Sem cópia?** Do gRPC até o `numpy`, a coluna é vista sem copiar quando a mensagem chega inteira e alinhada. Da memória para a GPU há uma cópia, com memória fixada se o PyTorch pedir. Nada disso é promessa: o teste mede e relata.

## Segurança

O simples funciona sozinho, e o perigoso não abre sem querer.

- Ao criar o banco, o servidor sorteia uma senha de acesso e a grava em `dados/token`, que só o dono do processo lê. O cliente na mesma máquina a encontra pela pasta; ninguém digita nada.
- O servidor só escuta em `127.0.0.1`. Para escutar fora, exige certificado TLS; sem ele, não sobe.
- No MVP há **uma** senha, com acesso a tudo. Usuários e permissões ficam para a SPEC-015.

## Requisitos

- **JEPA-0009-R1** Tensor em BF16 DEVE sair como `UInt16` com a extensão `jepadb.bf16`, e NÃO DEVE sair como `HalfFloat`.
- **JEPA-0009-R2** A resposta de gravação DEVE vir depois de o dado estar no disco, e DEVE dizer até que passo.
- **JEPA-0009-R3** Reenviar um passo confirmado DEVE ser aceito se for igual, e recusado com `JEPA_E_CONFLICT` se for diferente.
- **JEPA-0009-R4** Com a fila cheia, o servidor DEVE responder `JEPA_E_BUSY` com o tempo sugerido, e o cliente DEVE esperar e reenviar. Nenhum dos dois PODE descartar em silêncio.
- **JEPA-0009-R5** Toda leitura DEVE trazer época, papel, LSN do retrato e erro de reconstrução, e DEVE recusar o que não couber na precisão pedida.
- **JEPA-0009-R6** Lote de replay DEVE trazer trajetória, primeiro passo, chance e peso de cada janela, e a identidade da política. A mesma semente, no mesmo LSN, DEVE dar os mesmos lotes.
- **JEPA-0009-R7** No modo de só mídia, a resposta NÃO DEVE trazer latente.
- **JEPA-0009-R8** Toda chamada DEVE apresentar a senha de acesso, também em `127.0.0.1`. Fora dele, o servidor NÃO DEVE subir sem TLS. A senha NÃO DEVE aparecer em registro nem em mensagem de erro.
- **JEPA-0009-R9** Versão de API desconhecida DEVE dar `JEPA_E_UNSUPPORTED`.
- **JEPA-0009-R10** Tamanho de mensagem, passos por pedido e chamadas ao mesmo tempo DEVEM ter teto. Cliente lento NÃO DEVE fazer a memória do servidor crescer sem limite.
- **JEPA-0009-R11** O cliente Python DEVE funcionar só com `pyarrow` e `numpy`; `torch` e `jax` são opcionais.
- **JEPA-0009-R12** O comando `verify` DEVE conferir log, catálogo e todos os blocos sem mudar nada, e DEVE sair com código diferente de zero se achar defeito.
- **JEPA-0009-R13** O cliente DEVE conhecer a época pelo *hash* do arquivo de pesos, e NÃO PODE registrar uma época só pelo nome.

## Parâmetros

| Nome | Inicial | Para quê |
|---|---|---|
| `server.listen` | `127.0.0.1:7432` | Onde escutar |
| `server.max_message_bytes` | 64 MiB | Teto de uma mensagem; 128 passos de referência |
| `server.max_read_steps` | 65.536 | Passos em um pedido de leitura |
| `server.max_calls` | 64 | Chamadas ao mesmo tempo; acima disso, `JEPA_E_BUSY` |
| `server.stream_buffer` | 2 lotes | Quanto o servidor prepara antes de o cliente ler |

## Falhas e recuperação

| Falha | Resposta |
|---|---|
| Conexão cai no meio da gravação | O que foi confirmado fica. O cliente pergunta até onde foi e reenvia o resto |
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
- Dois arquivos de pesos diferentes com o mesmo nome dão épocas diferentes (cobre JEPA-0009-R13).

## Questões em aberto

- **Q1. Subir o servidor sozinho?** Quem treina num caderno não quer abrir outro terminal. Recomendação: `jepadb.connect("dados/")` sobe o servidor da pasta se ele não estiver no ar e o binário existir.
- **Q2. Vários treinadores na mesma tabela.** Cada um pede a sua parte pelo número do lote. Recomendação: começar assim, sem coordenação no servidor.
