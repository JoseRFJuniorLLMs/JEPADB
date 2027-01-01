#!/usr/bin/env python3
"""Contas de dimensionamento das specs do JEPADB. So biblioteca padrao.

Nada aqui e medicao: sao multiplicacoes sobre hipoteses declaradas.
Uso: python3 dimensionamento.py > resultado-dimensionamento.txt
"""
KIB, MIB, GIB, TIB = 1024, 1024**2, 1024**3, 1024**4
KB, MB, GB, TB = 10**3, 10**6, 10**9, 10**12


def linha(nome, valor, nota=""):
    print(f"  {nome:<58} {valor:>18}  {nota}".rstrip())


def titulo(t):
    print(f"\n== {t}")


# ---------------------------------------------------------------- hipoteses
NP, D, BYTES_DIM = 256, 1024, 2
HZ, FLUXOS, K = 10, 1000, 16
F00, F01, F10 = 0.50, 0.30, 0.20  # mistura de niveis suposta no documento 2

patch = D * BYTES_DIM
passo = NP * patch
assert patch == 2048 and passo == 524_288

titulo("A. Carga de referencia (256 patches, d=1024, 2 bytes/dim, 10 Hz)")
linha("bytes por patch", f"{patch}")
linha("bytes por passo", f"{passo}", "= 512 KiB = 524,3 kB")
linha("MB/s por fluxo", f"{passo*HZ/MB:.3f}", "documento 2 diz 5,12")
hora = passo * HZ * 3600
linha("GB por hora, 1 fluxo", f"{hora/GB:.2f}", f"= {hora/GIB:.2f} GiB")
linha("TB por dia, 1 fluxo", f"{hora*24/TB:.3f}")
linha("GB/s, 1.000 fluxos", f"{passo*HZ*FLUXOS/GB:.3f}", "documento 2 diz 5,12")
dia = hora * 24 * FLUXOS
linha("TB por dia, 1.000 fluxos", f"{dia/TB:.1f}", "documento 2 diz 442")
linha("TB por dia se 512 KB = 512.000 bytes", f"{512_000*HZ*FLUXOS*86400/TB:.1f}",
      "origem do 442: KB decimal no lugar de KiB")
linha("TB por bilhao de patches (bruto)", f"{patch*1e9/TB:.3f}")
linha("horas de 1 fluxo para 1 bilhao de patches", f"{1e9/(NP*HZ*3600):.1f}")
linha("Mbit/s de latente por fluxo", f"{passo*HZ*8/1e6:.1f}",
      "comparar com o bitrate do video de origem")

titulo("B. Formas tiradas dos artigos (ver REFERENCIAS.md)")
tok = (16 // 2) * (224 // 16) ** 2
linha("V-JEPA, clipe 16x224, tubo 2x16x16: tokens", f"{tok}", "conta nossa")
linha("  bytes por clipe com d=1024, 2 bytes", f"{tok*1024*2}", "d=1024 e hipotese")
ac = 16 * 16 * 1408 * 2
linha("V-JEPA 2-AC, mapa 16x16x1408, 2 bytes: bytes/passo", f"{ac}")
linha("  MB/s a 4 passos/s", f"{ac*4/MB:.3f}")
linha("  GB por hora", f"{ac*4*3600/GB:.2f}")
linha("  GB para 62 h", f"{ac*4*3600*62/GB:.1f}")

titulo("C. Indice ingenuo por patch (1 h, 1.000 fluxos)")
n = NP * HZ * 3600 * FLUXOS
linha("patches", f"{n:.4g}")
linha("limite de um id de 4 bytes", f"{2**32:.4g}", "4 bytes NAO enderecam 9,2e9 nos")
for nome, arestas, b in (("M=32, 32 arestas, id 4 B (conta do documento)", 32, 4),
                         ("M=32, 64 arestas na camada 0, id 4 B", 64, 4),
                         ("M=32, 64 arestas na camada 0, id 8 B", 64, 8)):
    linha(nome, f"{n*(patch+arestas*b)/TB:.2f} TB")

titulo("D. Indice de cena (1 vetor de 2.048 bytes por item)")
R, PQ = 64, 32
no = patch + 4 + R * 4
linha("bytes por no em disco (vetor+grau+64 ids de 4 B)", f"{no}",
      "so cabe 1 no por setor de 4 KiB")
for nome, itens in (
    ("1 fluxo, 1 dia, todo passo", HZ * 86400),
    ("1 fluxo, 1 dia, so keyframes (K=16)", HZ * 86400 // K),
    ("1.000 fluxos, 1 dia, todo passo", HZ * 86400 * FLUXOS),
    ("1.000 fluxos, 1 dia, so keyframes", HZ * 86400 * FLUXOS // K),
    ("1 bilhao de itens", 10**9)):
    print(f"  {nome}: {itens:,} itens | varredura exata {itens*patch/GB:,.1f} GB"
          f" | disco {itens*4096/GB:,.1f} GB | RAM dos codigos de {PQ} B {itens*PQ/GB:,.2f} GB")
linha("insercoes/s, 1.000 fluxos, todo passo", f"{HZ*FLUXOS}",
      "FreshDiskANN relata ~1.800/s sustentados")
linha("insercoes/s, 1.000 fluxos, so keyframes", f"{HZ*FLUXOS/K:.0f}")

titulo("E. Codec de residuo")
blocos = D // 64
for nome, por_bloco in (("so escala de 2 B (simetrico)", 2),
                        ("escala 2 B + zero_point 1 B", 3),
                        ("escala 4 B (f32)", 4)):
    linha(f"SQ4: {nome}", f"{D//2 + blocos*por_bloco}",
          "fecha os 544 do documento 2" if por_bloco == 2 else "")
sq4 = D // 2 + blocos * 2
p_frame = NP * (F01 * sq4 + F10 * patch)
lat = ((K - 1) * p_frame + passo) / K
linha("bytes por passo P (50/30/20)", f"{p_frame:.0f}", f"= {p_frame/KIB:.1f} KiB")
linha("media com keyframe a cada 16", f"{lat:.0f}", f"= {lat/KIB:.1f} KiB = {lat/KB:.1f} kB")
# colunas fixas por passo: cena, acao de 7 f32, niveis, modos, validade, ids e tempos
fixo = 2048 + 28 + 64 + 32 + 32 + 64
tot = lat + fixo
linha("com colunas fixas do passo", f"{tot:.0f}", f"= {tot/KIB:.1f} KiB = {tot/KB:.1f} kB")
linha("razao de compressao", f"{(passo+fixo)/tot:.2f}", "documento 2: ~175 KB e ~3x")
linha("compressao maxima com keyframe a cada 16 (tudo nivel 00)", f"{K*(passo+fixo)/(passo+K*fixo):.1f}")
linha("TB/dia, 1.000 fluxos, com codec", f"{tot*HZ*FLUXOS*86400/TB:.1f}")

titulo("F. Custo de acesso aleatorio a UM passo")
medio = passo + (K - 1) / 2 * p_frame
linha("bytes lidos, camada sem cadeia", f"{passo}")
linha("bytes lidos em media, com cadeia K=16", f"{medio:.0f}", f"= {medio/passo:.2f}x o bruto")
linha("bytes lidos, pior caso", f"{passo+(K-1)*p_frame:.0f}", f"= {(passo+(K-1)*p_frame)/passo:.2f}x")
for jan in (16, 32, 64):
    # janela de jan passos em posicao uniforme dentro do GOP
    s = 0
    for ini in range(K):
        fim = ini + jan
        gops = -(-fim // K)
        s += gops * passo + (fim - gops) * p_frame
    linha(f"janela de {jan} passos: lido com codec / bruto", f"{s/K/(jan*passo):.2f}")

titulo("G. Consulta de rollouts: 32 rollouts de H=16")
passos = 32 * 16
linha("bytes com patches absolutos", f"{passos*passo/MB:.1f} MB")
linha("bytes so com cena + acao", f"{passos*(2048+28)/MB:.2f} MB")
for bw in (1, 3, 6):
    linha(f"tempo minimo de leitura dos patches a {bw} GB/s", f"{passos*passo/(bw*GB)*1000:.0f} ms",
          "banda e hipotese")

titulo("H. Shard, WAL e colunas de apoio")
for alvo in (256 * MIB, GIB):
    linha(f"passos por shard de {alvo//MIB} MiB, absoluto", f"{alvo//(passo+fixo)}",
          f"= {alvo/(passo+fixo)/HZ:.0f} s de 1 fluxo")
    linha(f"passos por shard de {alvo//MIB} MiB, com codec", f"{alvo/tot:.0f}",
          f"= {alvo/tot/HZ:.0f} s de 1 fluxo")
linha("escrita fisica por fluxo (WAL + shard)", f"{2*passo*HZ/MB:.2f} MB/s")
linha("fluxos que 1 GB/s de escrita sustentada comporta", f"{int(GB//(2*passo*HZ))}",
      "sem folga; a banda e hipotese")
linha("matriz de adaptador d x d em f32", f"{D*D*4/MIB:.0f} MiB")
linha("tabela de prioridade, 12 B por passo, 1 bilhao", f"{12e9/GB:.0f} GB")
linha("arestas explicitas CSR, 24 B, 1 bilhao", f"{24e9/GB:.0f} GB")

titulo("I. Custo do vigia")
linha("produto externo d x d por patch (multiplicacoes)", f"{D*D:,}")
linha("covariancia exata de 8.192 amostras (G mult-soma)", f"{8192*D*D/1e9:.1f}",
      "uma vez por shard")
linha("pares distintos de dimensoes", f"{D*(D-1)//2:,}")
linha("fracao coberta por 512 pares", f"{512/(D*(D-1)//2)*100:.3f} %")

titulo("J. Sobre o HeraclitusDB 6.0.0 (numeros medidos em resultado-medida-heraclitus.txt)")
INLINE, REF, CRU = 132 * MB, 1074 * MB, 1249 * MB
B_VETOR, B_GRAFO, B_ATTR = 4569, 366, 623  # o ultimo vem do comentario da propria crate
linha("fluxos de referencia com o passo dentro do evento", f"{INLINE/(passo*HZ):.0f}", "132 MB/s medidos")
linha("fluxos de referencia com bloco por referencia", f"{REF/(passo*HZ):.0f}", "1.074 MB/s medidos")
linha("maquinas iguais a medida para 1.000 fluxos, inline", f"{passo*HZ*FLUXOS/INLINE:.0f}", "sem folga")
linha("maquinas iguais a medida para 1.000 fluxos, referencia", f"{passo*HZ*FLUXOS/REF:.1f}", "sem folga")
linha("expansao do corpo em JSON (hash do pedido)", f"{1872098/passo:.2f}x")
linha("fluxos por nucleo so com esse hash (16,4 ms/passo)", f"{1/0.0164/HZ:.0f}")
por_passo = B_GRAFO + B_ATTR
for nome, ev in (("1 fluxo, 1 evento por passo", HZ * 86400), ("1 fluxo, 1 evento por 16 passos", HZ * 86400 // 16),
                 ("1.000 fluxos, 1 evento por passo", HZ * 86400 * 1000), ("qualquer no., 1 commit a cada 200 ms", 5 * 86400)):
    linha(f"RAM/dia de grafo+atributos: {nome}", f"{ev*por_passo/GB:.2f} GB", f"{ev:,} eventos")
linha("RAM do HNSW para 1 milhao de cenas d=1024", f"{B_VETOR*1e6/GB:.2f} GB")
linha("cenas d=1024 que cabem em 32 GiB", f"{32*GIB//B_VETOR:,}")
linha("  em dias de 1 fluxo, so keyframes", f"{32*GIB/B_VETOR/(HZ*86400/16):.0f}")
linha("  em dias de 1 fluxo, todo passo", f"{32*GIB/B_VETOR/(HZ*86400):.1f}")
linha("fluxos que 459 insercoes/s sustentam, todo passo", f"{459/HZ:.0f}")
linha("fluxos que 459 insercoes/s sustentam, so keyframes", f"{459/(HZ/16):.0f}")
