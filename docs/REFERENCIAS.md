# Referências

O que foi lido, e o que tiramos de cada fonte. Resumos com nossas palavras. Quando a leitura foi parcial, está dito. Conta ou conclusão nossa está marcada como nossa nas specs.

## Modelos JEPA

### I-JEPA
Assran e outros, 2023. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243). Usamos: o alvo vem de um *encoder* EMA, com momento que vai de 0,996 a 1,0; prevê-se a representação de blocos; a máscara é aplicada na **saída** do *encoder* alvo, não na entrada; a perda é L2 média.

### V-JEPA
Bardes e outros, 2024. [arXiv:2404.08471](https://arxiv.org/abs/2404.08471v1). Usamos: tubos de 2×16×16; clipes de 16 quadros; máscara de cerca de 90 %; perda L1; EMA com parada de gradiente contra colapso. Os 1.568 *tokens* por clipe são conta nossa.

### V-JEPA 2
Assran e outros, 2025. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985). Usamos: na versão condicionada a ações, *encoder* congelado, mapa de 16×16×1408, ações e estados de 7 dimensões, 4 quadros por segundo, cerca de 62 horas de dado de robô; planejamento por entropia cruzada com horizonte 1 e replanejamento a cada passo; os autores relatam que a previsão repetida sobre si mesma acumula erro.

### Planejamento com modelos JEPA
*What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* [arXiv:2512.24497](https://arxiv.org/abs/2512.24497) (leitura parcial). Usamos: a melhor quantidade de passos de previsão no treino depende da tarefa.

### LeJEPA
Balestriero e LeCun, 2025. [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) (leitura parcial). Usamos: propõe uma distribuição gaussiana isotrópica como alvo dos *embeddings*, com um regularizador (SIGReg) por projeções aleatórias, sem EMA; distingue colapso completo de colapso dimensional.

### VICReg
Bardes, Ponce e LeCun, 2021. [arXiv:2105.04906](https://arxiv.org/abs/2105.04906v3). Usamos: o termo de variância por dimensão, com alvo de desvio 1, e o de covariância fora da diagonal. São termos de **treino**; usá-los como alarme é extrapolação nossa.

### RankMe
Garrido e outros, 2023. [arXiv:2210.02885](https://arxiv.org/abs/2210.02885). Usamos: posto efetivo como exponencial da entropia dos valores singulares; cerca de 25.600 amostras; posto alto é necessário, **não suficiente**; comparar só entre execuções do mesmo método. A fórmula deles não centraliza; a nossa centraliza, e isso está dito na SPEC-006.

### Arquitetura de agente autônomo
Dawid e LeCun, 2023, notas de aula sobre *A Path Towards Autonomous Machine Intelligence*. [arXiv:2306.02572](https://arxiv.org/abs/2306.02572) (leitura parcial). Usamos: os seis módulos (configurador, percepção, modelo de mundo, custo, memória de curto prazo, ator), e que a memória guarda estados, atuais e previstos, com o custo de cada um. O artigo original de LeCun, de 2022, está no [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf); **não conseguimos abri-lo** nesta rodada.

## Replay e prioridade

### PER
Schaul e outros, 2015. [arXiv:1511.05952](https://arxiv.org/abs/1511.05952). Usamos: priorizar muda a distribuição e cria viés; correção por peso de importância com expoente β que sobe até 1; item novo entra com prioridade máxima; na variante proporcional, α = 0,6 e β de 0,4 a 1, um sorteio por faixa de prioridade, e peso dividido pelo maior; sensibilidade a picos de ruído.

### Mistura defensiva
He e Owen, 2014. [arXiv:1411.3954](https://arxiv.org/abs/1411.3954) (leitura parcial). Usamos: se uma fatia `a` da mistura é a própria distribuição que se quer, a razão entre as duas não passa de `1/a`, ideia que eles atribuem a Hesterberg; e repartir as amostras entre as partes em número fixo nunca aumenta a variância.

### Aprendizado por curiosidade
Burda e outros, 2018. [arXiv:1808.04355](https://arxiv.org/abs/1808.04355). Usamos: o problema da "TV ruidosa", em que o erro de previsão atrai para o que é aleatório.

### RHO-LOSS
Mindermann e outros, 2022. [arXiv:2206.07137](https://arxiv.org/abs/2206.07137). Usamos: escolher pela perda **redutível** em vez da perda bruta, que tende a escolher exemplo ruidoso.

### Reverb
Cassirer e outros, 2021. [arXiv:2102.04736](https://arxiv.org/abs/2102.04736). Projeto parecido na parte de replay: tabelas em memória, amostradores e limitador de taxa. Segundo o artigo, queda entre *checkpoints* perde dado.

## Busca vetorial e quantização

### DiskANN
Subramanya e outros, 2019. [NeurIPS](https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html) (resumo). Índice de grafo em SSD, 1 bilhão de pontos com 64 GB de RAM. Os números são para vetores de 128 dimensões, não 1.024.

### FreshDiskANN
Singh e outros, 2021. [arXiv:2105.09613](https://arxiv.org/abs/2105.09613). Usamos: inserções e remoções contínuas a cerca de 1.800 por segundo cada, com fusão em segundo plano; códigos de 32 bytes em RAM.

### Filtered-DiskANN
Gollapudi e outros, 2023. [Resumo](https://dcreager.net/papers/Gollapudi2023/). Lido **só o resumo**: o grafo leva em conta os rótulos, em vez de filtrar depois.

### DiskANN em Rust
[Repositório](https://github.com/microsoft/DiskANN) e [crate](https://crates.io/crates/diskann), licença MIT na crate. Candidato para quando o índice não couber em RAM.

### RaBitQ
Gao e Long, 2024. [arXiv:2405.12497](https://arxiv.org/abs/2405.12497v1). Usamos: código de 1 bit por dimensão, com estimador sem viés e erro da ordem de 1/√D com alta probabilidade.

### PQ
Jégou, Douze e Schmid, 2011. [HAL](https://archivesic.ccsd.cnrs.fr/LJK_GI_LEAR/inria-00514462v1); lido por uma [cópia](https://jatin7gupta.github.io/Product-Quantization/PQ%20NN.pdf). Usamos: comparar consulta **não** quantizada com base quantizada erra menos do que quantizar as duas.

## Troca de modelo

### Drift-Adapter
Vejendla, 2025. [arXiv:2509.23471](https://arxiv.org/abs/2509.23471v1). Usamos: mapear a consulta nova para o espaço antigo por Procrustes, mapa de baixo posto ou rede residual; funciona entre modelos parecidos e cai muito quando a mudança é grande; adia a recodificação, não a elimina.

### Migração completa
*When the Bill Falls*, 2026. [arXiv:2611.20702](https://arxiv.org/abs/2611.20702). Usamos: reusar o índice antigo só muda **quando** se paga a recodificação; o adaptador deve ser comparado com o modelo **antigo**, e em quase todos os pares testados ficou abaixo dele.

## Reprodução de redes neurais

### Redes inteiras para compressão
Ballé, Johnston e Minnen, 2019. [Google Research](https://research.google/pubs/integer-networks-for-data-compression-with-latent-variable-models/) (resumo). Usamos: diferença mínima de ponto flutuante entre quem codifica e quem decodifica pode destruir a decodificação.

### Compressão aprendida reprodutível
2024. [arXiv:2410.09872](https://arxiv.org/abs/2410.09872). Usamos: as causas (ordem de operações paralelas, implementações diferentes) e que um só bit pode bastar.

### PyTorch, reprodutibilidade
[Documentação](https://docs.pytorch.org/docs/main/notes/randomness.html). Não há garantia entre versões, plataformas, nem entre CPU e GPU.

## Armazenamento e transporte

### Lance
Pace e outros, 2025. [arXiv:2504.15247](https://arxiv.org/abs/2504.15247v1) (leitura parcial) e [formato de tabela](https://jackye1995.github.io/lance/format/table/). Usamos: valores grandes guardados linha a linha com índice de repetição; manifestos imutáveis e versionados. Ter manifesto próprio é o motivo de não usá-lo como formato interno.

### Arrow
[Formato colunar](https://arrow.apache.org/docs/format/Columnar.html) e [Flight](https://arrow.apache.org/docs/17.0/format/Flight.html). Usamos: alinhamento recomendado de 8 ou 64 bytes; *tickets* opacos; *endpoints* lidos em paralelo. Não encontramos BF16 na página do formato.

### GPUDirect Storage
[Requisitos de O_DIRECT](https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html), [visão geral](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html) e [modo de compatibilidade](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/topics/cufile-compatibility.html). Usamos: é uma API explícita; cifra, compressão e conferência no cliente exigem passar pela CPU; sem suporte, cai para leitura comum mais cópia.

### Escrita condicional no S3
[Documentação](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html). Usamos: `If-None-Match: *` e `If-Match`, com respostas 412 e 409.

### Falha de fsync
Rebello e outros, 2020. [USENIX ATC](https://www.usenix.org/conference/atc20/presentation/rebello) (resumo). Usamos: depois de um `fsync` que falhou, a página pode ficar marcada como limpa. Repetir não conserta.

## Projetos parecidos

### stable-worldmodel
[Documentação](https://docs.lancedb.com/integrations/stable-worldmodel) e [artigo](https://www.lancedb.com/blog/stable-worldmodel-a-high-performance-platform-for-reproducible-world-model-research). Plataforma de pesquisa de modelos de mundo que grava episódios em Lance. Nas páginas lidas não há menção a latentes versionados por *encoder*, resíduo ou grafo.

### LeRobot sobre Lance
[Documentação](https://docs.lancedb.com/training/lerobot). Quadros, vídeos e metadados em três tabelas; aceita colunas derivadas, inclusive *embeddings*.

### Robo-DM
2025. [arXiv:2505.15558](https://arxiv.org/abs/2505.15558v1). Um arquivo por episódio de robô, com vídeo comprimido e ações alinhadas no tempo.

### Modelos de mundo por busca em memória
2025. [arXiv:2510.16123](https://arxiv.org/abs/2510.16123). Prevê o próximo latente procurando transições parecidas já gravadas. Apoia o uso U2, e mostra que o resultado depende de quanto o acervo cobre o espaço.

## Privacidade

### Reconstrução de imagem a partir de representações
2025. [arXiv:2506.07803](https://arxiv.org/abs/2506.07803v1). Uma rede treinada reconstrói imagens reconhecíveis a partir de *encoders* congelados, entre eles o DINOv2. Os modelos JEPA **não** aparecem na lista; tratar o latente como possível dado pessoal é precaução nossa.

### *Nonce* por registro
TLS 1.3, [RFC 8446](https://www.rfc-editor.org/rfc/rfc8446), seção 5.3, e ChaCha20-Poly1305, [RFC 8439](https://www.rfc-editor.org/rfc/rfc8439). Usamos: o número da parte entra por XOR no *nonce*, e com a mesma chave um *nonce* nunca se repete. A cifra é conferida pelo vetor da seção 2.8.2 da RFC 8439. Não foi possível reabrir as duas páginas ao escrever: falta conferir a citação na fonte.

### LGPD
[Lei 13.709/2018](https://planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm), arts. 5, 11, 12, 16, 18 e 46.

## Motor

### HeraclitusDB
[Repositório](https://github.com/JoseRFJuniorLLMs/HeraclitusDB), commit `8ec526b3`. Lido no código; ver [SPEC-011](specs/11-reaproveitamento-heraclitusdb.md).

### I-JEPA-Agro
[Repositório](https://github.com/JoseRFJuniorLLMs/i-jepa-agro), commit `ad32bb8`.
