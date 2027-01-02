# SPEC-010 — Testes, benchmarks e roadmap

## Testes
Unit: quantização, estatística, IDs e validação. Property: encode/decode, framing, offsets, LSN, idempotência e catálogo. Integration: WAL/manifest/catalog/shards. Recovery: crash injection. Differential: reconstrução vs baseline absoluto. ML quality: recall, trustworthiness, rollout continuity e viés de replay. Fuzz: headers, comprimentos, checksums, payloads, masks. Compatibility: fixtures e rejeição correta de formatos incompatíveis.

## Benchmarks
Informar CPU/RAM/NVMe/SO/Rust/flags/dataset/seed/distribuição/cache/parâmetros/commit. Medir ingest records/s e bytes/s, p50/p95/p99 ACK, flush, storage amplification, bytes por patch/step/trajectory, compressão/erro, decode CPU/GPU, ANN recall@k/latência, replay throughput, custo watchdog e recovery time.

## Baselines
BF16 bruto, Arrow/IPC, Parquet, HDF5, LanceDB quando aplicável, HNSW sobre resumo, codec sem predição e com predição. Mesmos dados, hardware e precisão. Não generalizar um workload.

## Fases
0 contratos, formatos, invariantes e fixtures.  
1 motor durável: WAL, manifest, catalog, storage, recovery, CLI verify.  
2 modelo JEPA: epoch, ingestão, patches/masks/actions, shards e provenance.  
3 codec: keyframes, SQ4 experimental, decoder e error budget.  
4 watchdog e quarentena.  
5 consultas: índices, transições e replay.  
6 Flight/Python/PyTorch/JAX.  
7 fuzz, fault injection, benchmarks, hardening e RC.

## Gate de release
Recovery automatizado, formatos documentados, migração/compatibilidade, fuzz dos parsers críticos, benchmarks reproduzíveis, SBOM, auditoria de dependências e política de segurança. Treinamento de modelos, cluster distribuído e GPU storage obrigatório ficam fora do roadmap inicial.

---

# Detalhamento

**Estado:** rascunho; nada implementado, nenhum benchmark do JEPADB feito.

## Experimento de valor: a pergunta que decide o projeto

> **Treinar com a amostragem do JEPADB melhora o modelo em relação à amostragem uniforme, com o mesmo número de amostras?**

Se a resposta for não, índice aproximado, grafo, codec e prioridade não têm para quem existir. E a pergunta **não precisa do banco**: responde-se com latentes em arquivo, `numpy` e um preditor pequeno. Por isso ela vem primeiro.

### Desenho

- **Tarefa:** prever o próximo estado latente, `z[t+1]` a partir de `z[t]` e da ação, com *encoder* congelado.
- **Orçamento igual:** mesmo número de amostras, mesmo modelo, mesma taxa de aprendizado, mesma lista de sementes.

| Braço | Amostragem |
|---|---|
| A. Uniforme | Todo passo com a mesma chance |
| B. Uniforme por trajetória | Evita que trajetória longa domine |
| C. **JEPADB** | Mistura de prioridade, recentes e âncoras, com peso de importância ([SPEC-007](07-active-replay-e-consultas.md)) |
| D. C sem o peso | Mostra o efeito da correção |
| E. Só surpresa | O caso ingênuo, sensível a ruído |

- **Dados:** dois conjuntos, com uma parte de teste separada **por trajetória**, nunca por passo.
- **Medida principal:** erro relativo de previsão em 1, 4 e 8 passos, na parte de teste, com média **uniforme**.
- **Medidas secundárias:** o mesmo erro nos 10 % de transições mais difíceis; sucesso em planejamento, se houver simulador; tempo total, contando o custo de calcular prioridades.
- **Repetições:** ao menos 10 sementes por braço, comparadas em pares, com intervalo de confiança de 95 %.
- **Controle:** o gerador sintético do `jepa-testkit`, com uma região de ruído puro ("TV ruidosa") de tamanho conhecido.
- Tudo isso é escrito e publicado **antes** de rodar.

### Critério de desistência

Comparando C com o melhor entre A e B:

| Resultado | Decisão |
|---|---|
| Melhora de ao menos 5 % na medida principal nos dois conjuntos, com o intervalo todo acima de zero | Seguir o plano inteiro |
| Empate na principal, e ao menos 10 % de melhora nas transições difíceis | Seguir com replay; adiar índice aproximado e codec até haver usuário |
| Melhora só no conjunto sintético | Não seguir com prioridade. Rever a tese |
| Sem melhora, ou piora | **Parar** prioridade, grafo, índice aproximado e codec. O JEPADB fica como armazém versionado de latentes com replay uniforme, **ou o projeto encerra** |

Os 5 % e 10 % são escolha nossa, para o resultado compensar a complexidade. O dono pode mudar, mas antes de rodar.

### Resultado no conjunto sintético

01/01/2027: **não passou.** C empatou com a uniforme: +0,0 % na principal (-0,2 % a +0,3 %) e +0,0 % nas difíceis (-0,3 % a +0,4 %), em 20 sementes. Gastar em treino uniforme a conta de reavaliar o acervo rendeu +3,8 %. Nos outros sete cenários, com dez sementes cada, C também não chegou à meta. Números, limites e comando em [experimentos/valor/RESULTADO.md](../../experimentos/valor/RESULTADO.md). O que fazer com isso, pela tabela acima, é decisão do dono.

### Conjuntos de dados

| Conjunto | Passos no tempo | Ações | O que prova | Licença |
|---|---|---|---|---|
| I-JEPA-Agro (folhas de soja) | não | não | Época, índice, vigia, proveniência | Dados do dono; **modelo CC-BY-NC-4.0** |
| Sintético do `jepa-testkit` | sim | sim | Replay, ruído, colapso, drift, com resposta conhecida | Nosso |
| **PushT** (pessoas empurrando um bloco em T num simulador 2D), na versão do LeRobot | sim | sim | Replay, rollout, planejamento em máquina modesta. [Plano](../../experimentos/valor/PLANO-PUSHT.md) | MIT, lida na página do conjunto em 02/01/2027 |
| **DROID** (braço robótico real), só uma fração | sim | sim | Vídeo real; é o dado usado no V-JEPA 2-AC | **A conferir** para os dados |

Recomendação: **sintético e PushT** no experimento. PushT é pequeno, tem ação e simulador. Nenhum dado entra no projeto antes de a licença ser lida na fonte e anotada aqui. O *encoder* também precisa de licença compatível: o do I-JEPA-Agro não serve para produto comercial.

## Plano por fases

> **Proposta P8.** A ordem muda em relação à lista acima: o experimento vem primeiro, e o codec sai da frente do replay.

| Fase | Entrega | Critério de saída | Se atrasar, cortar |
|---|---|---|---|
| **0. Valor** | Experimento acima, com arquivos e sem banco. Bloco de exemplo do formato | Relatório publicado e decisão tomada | Nada: é o que decide o resto |
| **1. Motor** | `jepa-format`, `-wal`, `-storage`, `-catalog`; comando `verify`; cifra por trajetória | Testes de queda verdes; 20 fluxos de referência por 1 h sem perder passo confirmado, ou o limite real medido | Camada fria |
| **2. Modelo JEPA** | Épocas, ingestão, vigia, anotações, busca **exata**. I-JEPA-Agro migrado | Mistura de épocas impossível; colapsos sintéticos detectados | Percentis por fonte |
| **3. Replay** | Amostrador, Flight, cliente Python, PyTorch | O experimento da fase 0 repetido pelo banco dá o mesmo resultado | JAX |
| **4. Codec** | `DELTA_COPY` e SQ4 na compactação | Limite de erro provado; razão medida de ao menos 1,5 | A fase toda |
| **5. Ciclo de vida** | Retenção, exclusão, cópia, camada fria | Exclusão verificada de ponta a ponta | Camada fria em nuvem |
| **6. Recuperação** | Rollouts, pares divergentes, adaptadores, índice em disco | Recall medido; utilidade em planejamento medida | Índice em disco |
| **7. Endurecimento** | *Fuzz*, falhas, documentação, candidato a versão | *Gate* de release acima | — |

A exclusão pode ser antecipada para antes da fase 3: **é obrigatória antes do primeiro dado com pessoa**. Não há prazo estimado: falta base para isso.

O MVP são as fases 0 a 3.

**Fase 3, critério de saída cumprido em 02/01/2027:** pelo banco, o experimento deu o mesmo erro que por arquivo, com diferença de -0,07 % (-0,19 a +0,04), e nenhum bit saiu diferente ([resultado](../../experimentos/valor/RESULTADO-BANCO.md)).

### O *gate* de release, na versão 0.1.0

| Exigência | Como está |
|---|---|
| Recuperação automática | Queda simulada em toda operação de disco, e `kill -9`, a cada envio ao GitHub |
| Formatos documentados | [SPEC-003](03-modelo-de-dados-e-formato.md) e [SPEC-008](08-durabilidade-e-recuperacao.md) |
| Migração e compatibilidade | **Parcial.** Arquivo de outra versão é recusado com erro claro. Não há migração, e as notas da versão dizem isso |
| *Fuzz* dos *parsers* críticos | Blocos (`malformado.rs`), arquivos de blocos (`estragos.rs`), registros do log, e as mensagens que chegam pela rede (`jepa-server/tests/malformado.rs`) |
| Medidas que se repetem | Saída e comando em [contas](contas/) e em `experimentos/` |
| SBOM | Vai dentro do pacote, com as licenças de terceiros (`pacote/montar.py`) |
| Auditoria de dependências | `cargo audit` a cada mudança do `Cargo.lock` e uma vez por semana (`pacote.yml`). Nenhuma falha conhecida. Uma exceção anotada em `.cargo/audit.toml`: o `chrono`, que vem com o Arrow, está sem quem o mantenha |
| Política de segurança | [SECURITY.md](../../SECURITY.md) |
| Instalação limpa | O pacote é instalado, usado, derrubado, conferido e removido em três sistemas sem Rust, e com o `pyarrow` e o `numpy` mais velhos que o cliente aceita (`pacote/testar.py`) |

As notas estão em [0.1.0](../lancamentos/0.1.0.md), como rascunho. Publicar depende do dono. Com o sim dele, são dois passos: tirar a linha "Draft" das notas e criar a etiqueta `v0.1.0`. O GitHub repete tudo desta tabela naquele *commit* e só então abre a página com os arquivos (`pacote.yml`, tarefa `lancar`). O PyPI fica para depois: pede uma conta, que só o dono pode abrir. Os nomes `jepadb` e `jepadb-server` estavam livres lá em 02/01/2027.

## Requisitos

- **JEPA-0010-R1** Nenhuma fase de 4 a 6 DEVE começar sem a decisão da fase 0 registrada em [DECISOES](../DECISOES.md).
- **JEPA-0010-R2** Resultado publicado DEVE trazer máquina, versão, dados, semente, comando e saída bruta, e DEVE incluir o que deu errado.
- **JEPA-0010-R3** Meta DEVE ser escrita como meta, e medida como medida.
- **JEPA-0010-R4** Comparação com outro sistema DEVE usar os mesmos dados, precisão e máquina, e a configuração recomendada pelo outro sistema.
- **JEPA-0010-R5** Conjunto de dados e modelo DEVEM ter licença conferida na fonte e anotada antes do uso.
- **JEPA-0010-R6** Cada requisito DEVE ter ao menos um teste que o cite pelo ID. O que não tem DEVE estar em `scripts/regras.py` com o motivo: é conferido ali mesmo, é regra de trabalho, ou espera uma fase que não começou. O CI recusa o que não estiver em lugar nenhum.

## Metas a medir

São **metas**, não resultados. Máquina de referência: 8 núcleos, 32 GB de RAM, um NVMe.

| Meta | Valor | Como medir |
|---|---|---|
| Ingestão sustentada | 20 fluxos de referência (105 MB/s) por 1 h | Gerador a 10 Hz; passos confirmados contra relidos após queda |
| Confirmação, p99 | até 400 ms com os parâmetros iniciais | Do envio à resposta, no cliente |
| Reabrir com 1 milhão de blocos | até 10 s com *checkpoint* | Processo derrubado, disco frio |
| Entrega de janelas de 16 passos | 80 % da banda medida com `fio` no mesmo padrão | Flight local, cache frio e quente, relatados à parte |
| Busca exata, 1 milhão de cenas | até 100 ms | d = 1.024; p50 e p99 |
| Vigia | até 5 % de uma CPU por fluxo | Com e sem o vigia, mesmo dado |
| Falso alarme do vigia | até 1 em 1.000 janelas saudáveis | Conjunto de referência, nunca usado para ajustar |

O que já foi medido fica na spec de cada parte, com a saída em [contas](contas/): a confirmação pela rede e a entrega de janelas, que fica em 42 % do `fio` e **não cumpre a meta**, na [SPEC-009](09-api-e-integracao-ml.md#medido).

Baselines obrigatórios: arquivo cru com `mmap`, Arrow IPC e LanceDB. Se o arquivo cru com um índice simples empatar, isso é dito.

### Contra o que as equipes usam hoje

O concorrente de verdade não é outro banco: é a tubulação de arquivos. O dono pediu esta comparação em 01/01/2027.

| Caminho | O que faz a cada época de treino |
|---|---|
| **V1. Vídeo de novo** | Abre o MP4, decodifica, recorta, alinha com a ação do Parquet e passa pelo *encoder* congelado |
| **V2. MP4 com Parquet**, *encoder* fora da conta | Como V1, sem o *encoder*: mostra só o custo de decodificar e alinhar |
| **F1. WebDataset** | Lê latentes prontos de `.tar`, em sequência, com embaralhamento por memória |
| **F2. HDF5** | Lê janelas de latentes prontos, ao acaso |
| **F3. Arquivo cru com `mmap`** | Idem, com um índice de trajetórias em `numpy` |
| **J. JEPADB** | Recebe janelas por Flight, com peso e filtro de saúde |

Regras da medida:

1. **Mesmos dados, mesma janela, mesma máquina, mesma ordem de sorteio** onde o formato permitir. Onde não permitir, como no WebDataset, isso é dito.
2. **O custo de gerar e guardar os latentes entra na conta** de F1, F2, F3 e J: tempo de *encoder*, bytes em disco contra os do vídeo, e em quantas épocas o gasto se paga em relação a V1. Latente costuma ocupar mais que o vídeo ([SPEC-000](00-visao-e-principios.md)).
3. Medir janelas por segundo, tempo até o primeiro lote, CPU, memória e bytes lidos, com cache frio e quente.
4. Medir também o que o arquivo não faz sozinho, com o tempo do script que o substitui: sortear por surpresa, tirar trecho ruim, acrescentar dado durante o treino.
5. **Se um arquivo empatar ou ganhar, isso vai no relatório com o mesmo destaque.** F3 deve ser difícil de bater em leitura pura: ele não confere *checksum*, não filtra e não passa por rede.

V1 depende de *encoder* e vídeo com licença conferida ([JEPA-0010-R5](#requisitos)). Até lá, mede-se V2 com vídeo gerado por nós, e o tempo de *encoder* fica como parâmetro da conta, não como medida.

## Matriz de falhas

| Onde derrubar | O que se espera |
|---|---|
| Durante a escrita do bloco | Passo não confirmado some inteiro |
| Entre o bloco e o evento | Idem; bytes sobrando são cortados |
| Entre o evento e a resposta | Passo existe; o reenvio não duplica |
| Na publicação da compactação | Vale o antigo ou o novo, nunca os dois nem nenhum |
| Na exclusão | Ao voltar, a exclusão continua |
| Disco cheio, escrita curta, erro de `fsync` | Para de aceitar escrita, com erro claro; leitura continua |
| Bit trocado em bloco, evento, rodapé e *checkpoint* | Detectado. *Checkpoint* ruim só custa tempo |

## Critérios de aceitação

- O CI confere que todo ID de requisito aparece em algum teste, ou tem escrito por que não (cobre JEPA-0010-R6).
- O relatório do experimento falha sem máquina, versão, dados, semente e comando (cobre JEPA-0010-R2). Meta como meta e comparação justa com outro sistema, quem revisa o texto confere (JEPA-0010-R3 e JEPA-0010-R4).
- A decisão da fase 0 está escrita antes do código da fase 4 (cobre JEPA-0010-R1). Conjunto de dados não entra no experimento sem a licença e a versão anotadas (cobre JEPA-0010-R5).

## Questões em aberto

- **Q1. Quem roda a fase 0, e com que GPU?** Um preditor pequeno em PushT deve caber em uma GPU comum; confirmar em um ensaio curto.
- **Q2. Dez sementes bastam?** Recomendação: rodar 3 primeiro, medir a variação, e calcular quantas são precisas para enxergar 5 %.
