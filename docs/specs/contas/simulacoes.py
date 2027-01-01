#!/usr/bin/env python3
"""Simulacoes com dado SINTETICO usadas para conferir argumentos das specs.

Precisa de numpy. Nada aqui e benchmark do JEPADB (que ainda nao existe) nem
diz como um encoder real se comporta: serve para achar contraexemplo e checar
formula. Uso: python3 simulacoes.py > resultado-simulacoes.txt
"""
import numpy as np

G = np.random.default_rng(20270101)


def bf16(x):
    """binary32 -> BF16 com arredondamento ao par mais proximo -> binary32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32).reshape(np.shape(x))


def sq4(r, bloco=64):
    """SQ4 simetrico: codigo -7..7, escala BF16 por bloco, arredondada p/ cima."""
    b = r.reshape(-1, bloco).astype(np.float32)
    s = bf16(np.abs(b).max(1, keepdims=True) / 7 * np.float32(1 + 2**-7))
    q = np.where(s > 0, np.round(b / np.where(s > 0, s, 1)), 0)
    assert np.abs(q).max() <= 7
    return (q * s).reshape(r.shape).astype(np.float32), s


def titulo(t):
    print(f"\n== {t}")


def s1():
    titulo("S1. Codec: malha aberta x malha fechada (modo copia, d=1024, sem keyframe)")
    d, n, T = 1024, 64, 64
    eps_lo, eps_hi = 0.05, 0.60
    z = G.normal(size=(n, d)).astype(np.float32)
    vel = G.normal(size=(n, d)).astype(np.float32)
    passo = np.linspace(0.005, 0.12, n, dtype=np.float32)[:, None]
    seq = [bf16(z)]
    for _ in range(T):
        # deriva lenta na mesma direcao + ruido pequeno, norma mantida
        z = z + passo * vel + 0.01 * G.normal(size=z.shape).astype(np.float32)
        z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(d)
        seq.append(bf16(z.astype(np.float32)))
    rel = lambda a, b: np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    for nome, fechada in (("aberta (preve do estado verdadeiro)", False),
                          ("fechada (preve do reconstruido)", True)):
        rec = seq[0].copy()
        pior = {}
        cont = np.zeros(3, int)
        for t in range(1, T + 1):
            alvo = seq[t]
            pred_enc = rec if fechada else seq[t - 1]
            delta = rel(pred_enc, alvo)
            r = alvo - pred_enc
            out = rec.copy()                       # nivel 00: copia do reconstruido
            m1 = (delta > eps_lo) & (delta <= eps_hi)
            m2 = delta > eps_hi
            if m1.any():
                out[m1] = bf16(rec[m1] + sq4(r[m1])[0])
            out[m2] = alvo[m2]
            cont += [int((~m1 & ~m2).sum()), int(m1.sum()), int(m2.sum())]
            rec = out
            pior[t] = rel(rec, alvo).max()
        print(f"  {nome}: pior erro relativo  t=1 {pior[1]:.3f} | t=16 {pior[16]:.3f}"
              f" | t=64 {pior[64]:.3f} | niveis 00/01/10 = {cont.tolist()}")
    print(f"  limite eps_lo declarado: {eps_lo}")


def s2():
    titulo("S2. Limite de erro do SQ4 e precisao BF16 x binary16")
    r = (G.normal(size=(2000, 1024)) * 0.3).astype(np.float32)
    rq, s = sq4(r)
    e = np.linalg.norm(r - rq, axis=1)
    lim = np.sqrt((64 * (s.reshape(2000, -1) / 2) ** 2).sum(1))
    print(f"  SQ4: erro relativo medio {np.mean(e/np.linalg.norm(r,axis=1)):.3f};"
          f" erro/limite max {np.max(e/lim):.3f} (tem de ser <= 1)")
    x = G.normal(size=10**6).astype(np.float32)
    nrm = np.linalg.norm(x)
    print(f"  valores N(0,1): erro relativo BF16 {np.linalg.norm(x-bf16(x))/nrm:.2e}"
          f" | binary16 {np.linalg.norm(x-x.astype(np.float16).astype(np.float32))/nrm:.2e}")


def rankme(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = s / s.sum() + 1e-7
    return float(np.exp(-(p * np.log(p)).sum()))


def rho_off(x, pares=None):
    c = np.corrcoef(x, rowvar=False)
    if pares is None:
        m = ~np.eye(c.shape[0], dtype=bool)
        return float((c[m] ** 2).mean())
    return float((c[pares[0], pares[1]] ** 2).mean())


def s3():
    titulo("S3. Vigia: o que cada medida ve (d=1024, 8.192 amostras)")
    d, n, m = 1024, 8192, 512
    i = G.integers(0, d, 4 * m)
    j = G.integers(0, d, 4 * m)
    ok = i != j
    pares = (i[ok][:m], j[ok][:m])
    P = G.choice([-1.0, 1.0], size=(32, d)) / np.sqrt(32)  # esboco Rademacher r=32

    def baixo_posto(k):
        b = np.linalg.qr(G.normal(size=(d, k)))[0].T
        return G.normal(size=(n, k)) @ b * np.sqrt(d / k)

    casos = {
        "saudavel isotropico": G.normal(size=(n, d)),
        "posto 12 girado": baixo_posto(12),
        "posto 128 girado": baixo_posto(128),
        "posto 300 girado": baixo_posto(300),
        "espectro em lei de potencia (1/k)": (G.normal(size=(n, d)) / np.arange(1, d + 1) ** 0.5)
        @ np.linalg.qr(G.normal(size=(d, d)))[0] * 8,
        "cena parada, encoder isotropico": G.normal(size=(1, d)) + 0.05 * G.normal(size=(n, d)),
        "ruido puro sem informacao": G.normal(size=(n, d)),
        "colapso a constante + ruido unitario": 50 + G.normal(size=(n, d)),
    }
    print(f"  {'caso':<38}{'p5 desvio':>10}{'rho 512':>10}{'rho todos':>10}{'RankMe':>9}{'RankMe r=32':>13}")
    for nome, x in casos.items():
        sd = np.sqrt(x.var(0, ddof=1) + 1e-4)
        print(f"  {nome:<38}{np.percentile(sd,5):>10.3f}{rho_off(x,pares):>10.4f}{rho_off(x):>10.4f}"
              f"{rankme(x):>9.1f}{rankme(x @ P.T):>13.1f}")
    z = G.normal(size=(n, 32)) * np.r_[np.ones(4), np.full(28, 0.05)]
    q = np.linalg.qr(G.normal(size=(32, 32)))[0]
    print(f"  mesma nuvem em duas bases (d=32): rho eixos {rho_off(z):.4f} | girada {rho_off(z@q):.4f}"
          f" | RankMe {rankme(z):.2f} e {rankme(z@q):.2f}")
    vals = [rho_off_sub(casos['posto 128 girado']) for _ in range(20)]
    print(f"  rho com 512 pares, 20 sorteios (posto 128): media {np.mean(vals):.4f} desvio {np.std(vals):.4f}")
    # redundancia em bloco: 64 dimensoes iguais entre 1024
    x = G.normal(size=(n, d)); x[:, :64] = x[:, :1]
    vals = [rho_off_sub(x) for _ in range(20)]
    print(f"  64 dimensoes identicas: rho todos {rho_off(x):.4f}; com 512 pares varia"
          f" de {min(vals):.4f} a {max(vals):.4f}; RankMe {rankme(x):.1f}")


_cache = {}


def rho_off_sub(x, m=512):
    if id(x) not in _cache:
        _cache.clear()
        _cache[id(x)] = np.corrcoef(x, rowvar=False)
    c = _cache[id(x)]
    i = G.integers(0, c.shape[0], m)
    j = (i + G.integers(1, c.shape[0], m)) % c.shape[0]
    return float((c[i, j] ** 2).mean())


def s4():
    titulo("S4. Peso de importancia: mistura 50/30/20 (alvo = media uniforme)")
    N, B = 10_000, 64
    valor = G.gamma(2.0, 1.0, N)
    pri = (valor + 0.05) ** 0.8          # prioridade correlacionada com o valor
    comp = np.zeros((3, N))
    comp[0] = pri / pri.sum()
    comp[1, -2000:] = 1 / 2000           # recentes
    anc = G.choice(N, 500, replace=False)
    comp[2, anc] = 1 / 500               # ancoras
    nc = np.array([32, 19, 13])          # 50/30/20 de 64, arredondado
    q = (nc[:, None] / B * comp).sum(0)
    w_certo = 1 / (N * q)
    w_errado = 1 / (N * comp[0])
    est = {"peso com a probabilidade da mistura": [], "peso so com p_i (documento 2)": [], "sem peso": []}
    for _ in range(4000):
        idx = np.concatenate([G.choice(N, k, p=c) for k, c in zip(nc, comp)])
        est["peso com a probabilidade da mistura"].append((w_certo[idx] * valor[idx]).mean())
        est["peso so com p_i (documento 2)"].append((w_errado[idx] * valor[idx]).mean())
        est["sem peso"].append(valor[idx].mean())
    print(f"  valor verdadeiro: {valor.mean():.4f}")
    for k, v in est.items():
        v = np.array(v)
        print(f"  {k:<38} media {v.mean():.4f} +- {v.std()/np.sqrt(len(v)):.4f}  vies {100*(v.mean()/valor.mean()-1):+.1f} %")


def s5():
    titulo("S5. Prioridade do documento 2 na TV ruidosa (alpha=beta=1, omega=1, eps=0,01)")
    # ruido puro: surpresa alta, variancia epistemica 0; aprendivel: as duas medias
    for nome, r, s in (("ruido puro", 10.0, 0.0), ("aprendivel", 1.0, 1.0)):
        soma = r + s + 0.01
        mult = (r / 10) * s + 0.01
        print(f"  {nome:<12} ||r||={r:>4} sigma_ep={s}: soma {soma:>6.2f} | produto (proposto) {mult:.2f}")


def s6():
    titulo("S6. Adaptador entre epocas: cosseno p05 em ancoras x recall@10")
    d, n_anc, n_base, n_q = 128, 10_000, 20_000, 500
    # espaco com 40 grupos e espectro decrescente
    cent = G.normal(size=(40, d)) * 2
    esp = np.arange(1, d + 1) ** -0.5

    def amostra(n):
        x = cent[G.integers(0, 40, n)] + 3 * G.normal(size=(n, d)) * esp
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    Q = np.linalg.qr(G.normal(size=(d, d)))[0]
    S = Q @ np.diag(np.exp(G.normal(size=d) * 0.5)) @ np.linalg.qr(G.normal(size=(d, d)))[0]
    H = G.normal(size=(d, d)) / np.sqrt(d) * 3
    cent2 = cent + 0.0
    mapas = {
        "rotacao pura": lambda x: x @ Q,
        "rotacao + ruido 0,3": lambda x: x @ Q + 0.3 * G.normal(size=x.shape) / np.sqrt(d),
        "linear nao ortogonal": lambda x: x @ S,
        "nao linear": lambda x: np.tanh(x @ H * 2) @ Q,
    }
    nz = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    print(f"  {'mudanca do encoder':<24}{'Procrustes p50':>15}{'p05':>8}{'recall@10':>11}{'ridge p05':>11}{'recall@10':>11}")
    for nome, f in mapas.items():
        a1 = amostra(n_anc); a2 = nz(f(a1))
        base1 = amostra(n_base); base2 = nz(f(base1))
        q1 = base1[:n_q]; q2 = base2[:n_q]
        teste1 = amostra(4000); teste2 = nz(f(teste1))
        U, _, Vt = np.linalg.svd(a1.T @ a2)
        W = U @ Vt
        # ridge direto de E2 para E1
        R = np.linalg.solve(a2.T @ a2 + 1e-3 * np.eye(d), a2.T @ a1)
        certo = topk(q2, base2)
        res = []
        for volta in (W.T, R):
            cos = (nz(teste2 @ volta) * teste1).sum(1)
            achou = topk(nz(q2 @ volta), base1)
            rec = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(achou, certo)])
            res.append((np.median(cos), np.percentile(cos, 5), rec))
        print(f"  {nome:<24}{res[0][0]:>15.3f}{res[0][1]:>8.3f}{res[0][2]:>11.3f}{res[1][1]:>11.3f}{res[1][2]:>11.3f}")


def topk(q, base, k=10):
    s = q @ base.T
    s[np.arange(len(q)), np.arange(len(q))] = -np.inf  # a base comeca pelas consultas
    return np.argpartition(-s, k, axis=1)[:, :k]


if __name__ == "__main__":
    for f in (s1, s2, s3, s4, s5, s6):
        f()
