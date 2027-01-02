#!/usr/bin/env python3
"""Segundo experimento de valor, com o PushT. O desenho está em PLANO-PUSHT.md.

    python3 pusht.py preparar PASTA_DO_CONJUNTO --saida quadros.npz --licenca mit --versao COMMIT
    python3 pusht.py encoder  quadros.npz --saida latentes/          # cinco encoders, um por parte
    python3 pusht.py validar  quadros.npz latentes/ --jepadb ../../target/release/jepadb
    python3 pusht.py piloto   latentes/ --saida resultados/pusht-piloto.jsonl
    python3 pusht.py rodar    latentes/ --saida resultados/pusht.jsonl
    python3 pusht.py relatar  resultados/pusht.jsonl

Precisa de numpy, jax, pyarrow e av. O `validar` precisa também do `jepadb`.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np

import experimento as x

PARTES = 5
SEMENTES = range(1, 5)
LADO, PATCH, GRADE, DIM = 96, 16, 6, 32
LARGURA, CAMADAS, CABECAS = 64, 3, 4
PASSOS_ENCODER, LOTE_ENCODER = 4000, 128
VISTO = 0.5                                   # fração do quadro que o encoder vê no treino
INVERSA = 5.0                                 # peso de adivinhar a ação a partir de dois quadros
TELA = 512                                    # posição e ação vão de 0 a 512
MEXEU = 0.03                                  # fração dos pixels do bloco que mudou de lugar


# ── dados ───────────────────────────────────────────────────────────────────


def da_cor(ims, cor, folga):
    """Que pixels têm esta cor. Aos pedaços: o acervo inteiro em inteiros maiores não cabe na memória."""
    return np.concatenate([np.abs(p.astype(np.int16) - np.array(cor, np.int16)).max(-1) < folga
                           for p in np.array_split(ims, max(1, len(ims) // 512))])


def preparar(pasta, saida, licenca, versao):
    """Lê a pasta do LeRobot, na arrumação de um arquivo por demonstração (v2) ou de várias por
    arquivo (v3). Nas duas, a ordem dos nomes é a das demonstrações."""
    if not (licenca.strip() and versao.strip()):
        raise SystemExit("diga a licença lida na página do conjunto e a versão exata dele")
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    pasta = Path(pasta)
    info = json.loads((pasta / "meta/info.json").read_text())
    t = pa.concat_tables([pq.read_table(f, columns=["observation.state", "action", "episode_index", "frame_index"])
                          for f in sorted((pasta / "data").rglob("*.parquet"))], promote_options="permissive")
    t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    estado, acao = (np.stack(t[c].to_pylist()).astype(np.float32) for c in ("observation.state", "action"))
    ep = t["episode_index"].to_numpy()
    ims, n = np.empty((len(ep), LADO, LADO, 3), np.uint8), 0
    for f in sorted((pasta / "videos").rglob("*.mp4")):
        with av.open(str(f)) as v:
            for im in v.decode(video=0):
                if n < len(ims):
                    ims[n] = im.to_ndarray(format="rgb24")      # outro tamanho de quadro dá erro aqui
                n += 1
    if not n == len(ep) == info["total_frames"]:
        raise SystemExit(f"vieram {n} quadros e {len(ep)} linhas, e o conjunto diz ter {info['total_frames']}")
    # quadro e linha são do mesmo instante? O círculo azul tem de estar onde a linha diz.
    y, x_ = np.mgrid[0:LADO, 0:LADO] + 0.5
    azul = da_cor(ims, [65, 105, 225], 50)
    visto = azul.sum((1, 2)) >= 5
    c = np.stack([np.einsum("nij,ij->n", azul, k) / np.maximum(azul.sum((1, 2)), 1) for k in (x_, y)], 1)
    longe = np.hypot(*(c - estado * LADO / TELA).T)[visto]
    print(f"empurrador visto em {100 * visto.mean():.0f} % dos quadros, a {np.median(longe):.2f} pixel de onde a tabela diz "
          f"(99 %: {np.quantile(longe, 0.99):.2f})")
    if visto.mean() < 0.9 or np.quantile(longe, 0.99) > 3:
        raise SystemExit("quadro e tabela não batem")
    np.savez_compressed(saida, ims=ims, estado=estado, acao=acao, ep=ep, licenca=licenca, versao=versao)
    print(f"{len(ims)} quadros de {info['total_episodes']} demonstrações")


def bloco_mexeu(ims, estado, ep):
    """A transição t -> t+1 mudou o bloco de lugar? Vê-se pela cor dele, cinza-azulado, longe
    do empurrador: passar na frente do bloco também muda os pixels dele."""
    y, x_ = np.mgrid[0:LADO, 0:LADO] + 0.5
    bloco = da_cor(ims, [119, 136, 153], 40)
    px = (estado * LADO / TELA).astype(np.float32)[:, :, None, None]
    x_, y = x_.astype(np.float32), y.astype(np.float32)
    longe = (x_ - px[:, 0]) ** 2 + (y - px[:, 1]) ** 2 > 36
    mudou = ((bloco[1:] ^ bloco[:-1]) & longe[1:] & longe[:-1]).sum((1, 2)) / np.maximum(bloco[:-1].sum((1, 2)), 1)
    return np.r_[(mudou > MEXEU) & (ep[1:] == ep[:-1]), False]


def parte_de(ep):
    """A parte de teste de cada demonstração, sorteada uma vez."""
    n = ep.max() + 1
    return np.random.default_rng(0).permutation(n)[ep] % PARTES


# ── encoder ─────────────────────────────────────────────────────────────────


def rede_encoder():
    import jax
    import jax.numpy as jnp
    P = GRADE * GRADE

    def norma(v):
        return (v - v.mean(-1, keepdims=True)) / (v.std(-1, keepdims=True) + 1e-5)

    def iniciar(k):
        ks = iter(jax.random.split(k, 200))
        lin = lambda n, m, g=1.0: g * jax.random.normal(next(ks), (n, m)) / np.sqrt(n)
        bloco = lambda: {"qkv": lin(LARGURA, 3 * LARGURA), "o": lin(LARGURA, LARGURA, 0.3), "a": lin(LARGURA, 128, 1.4),
                         "b": lin(128, LARGURA, 0.3), "ca": jnp.zeros(128)}
        enc = {"e": lin(PATCH * PATCH * 3, LARGURA), "c": jnp.zeros(LARGURA), "pos": 0.5 * jax.random.normal(next(ks), (P, LARGURA)),
               "b": [bloco() for _ in range(CAMADAS)], "s": lin(LARGURA, DIM)}
        pred = {"e": lin(DIM, LARGURA), "a": lin(2, LARGURA), "pos": 0.5 * jax.random.normal(next(ks), (P, LARGURA)),
                "falta": 0.1 * jax.random.normal(next(ks), (LARGURA,)), "b": [bloco() for _ in range(2)], "s": lin(LARGURA, DIM),
                "ia": lin(2 * P * DIM, 128), "ib": lin(128, 2, 0.1)}
        return enc, pred

    def atencao(b, h, ver):
        """`ver`: quais peças podem ser olhadas."""
        n, p, _ = h.shape
        q, k, v = jnp.split((norma(h) @ b["qkv"]).reshape(n, p, CABECAS, -1), 3, -1)
        s = jnp.einsum("nphd,nqhd->nhpq", q, k) / np.sqrt(q.shape[-1])
        s = jax.nn.softmax(jnp.where(ver[:, None, None, :], s, -1e9), -1)
        h = h + jnp.einsum("nhpq,nqhd->nphd", s, v).reshape(n, p, -1) @ b["o"]
        return h + jax.nn.gelu(norma(h) @ b["a"] + b["ca"]) @ b["b"]

    def codificar(enc, im, ver):
        n = im.shape[0]
        v = im.astype(jnp.float32) / 127.5 - 1.0
        v = v.reshape(n, GRADE, PATCH, GRADE, PATCH, 3).swapaxes(2, 3).reshape(n, P, -1)
        h = v @ enc["e"] + enc["c"] + enc["pos"]
        for b in enc["b"]:
            h = atencao(b, h, ver)
        return norma(h @ enc["s"])

    def prever(pred, z, ver, a):
        h = jnp.where(ver[..., None], z @ pred["e"], pred["falta"]) + pred["pos"] + (a @ pred["a"])[:, None]
        tudo = jnp.ones(ver.shape, bool)
        for b in pred["b"]:
            h = atencao(b, h, tudo)
        return norma(h @ pred["s"])

    def custo(ps, alvo, im, im2, a, ver):
        enc, pred = ps
        tudo = jnp.ones(ver.shape, bool)
        y = jax.lax.stop_gradient(codificar(alvo, im2, tudo))
        erro = jnp.abs(prever(pred, codificar(enc, im, ver), ver, a) - y).mean()
        # a ação que levou de um quadro ao outro: sem isto ele ignora o empurrador, que é pequeno
        z, z2 = codificar(enc, im, tudo), codificar(enc, im2, tudo)
        par = jnp.concatenate([z, z2], -1).reshape(z.shape[0], -1)
        erro += INVERSA * jnp.abs(jax.nn.gelu(par @ pred["ia"]) @ pred["ib"] - a).mean()
        # contra colapso: cada número varia de um quadro para outro, e dois não repetem o mesmo
        c = z - z.mean(0)
        desvio = jnp.sqrt((c**2).mean(0) + 1e-4)
        cov = jnp.einsum("npi,npj->pij", c, c) / z.shape[0]
        fora = (cov**2).sum((1, 2)) - (jnp.diagonal(cov, axis1=1, axis2=2) ** 2).sum(1)
        return erro + 1.0 * jax.nn.relu(0.5 - desvio).mean() + 0.02 * fora.mean() / DIM

    @partial(jax.jit, static_argnames="total")
    def passo(est, im, im2, a, ver, total):
        ps, alvo, m, v, t = est
        lr = 1e-3 * jnp.minimum((t + 1) / 200, 0.5 * (1 + jnp.cos(jnp.pi * t / total)))
        c, g = jax.value_and_grad(custo)(ps, alvo, im, im2, a, ver)
        t = t + 1
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = jax.tree.map(lambda v, g: 0.98 * v + 0.02 * g * g, v, g)
        ps = jax.tree.map(lambda p, m, v: p - lr * m / (1 - 0.9**t) / (jnp.sqrt(v / (1 - 0.98**t)) + 1e-8), ps, m, v)
        alvo = jax.tree.map(lambda x, p: 0.995 * x + 0.005 * p, alvo, ps[0])
        return (ps, alvo, m, v, t), c

    return jax, jnp, iniciar, jax.jit(codificar), passo


def treinar_encoder(ims, a, ep, treino, semente, passos=PASSOS_ENCODER, guardar=None, cada=250):
    """`treino`: quadros que ele pode ver. Devolve os latentes de todos, e os pesos.

    `guardar`: arquivo com o estado a cada `cada` passos. Se a máquina parar, o treino
    continua dali, e dá o mesmo que daria sem parar."""
    jax, jnp, iniciar, codificar, passo = rede_encoder()
    ps = iniciar(jax.random.key(semente))
    zero = jax.tree.map(jnp.zeros_like, ps)
    est = (ps, ps[0], zero, jax.tree.map(jnp.zeros_like, ps), jnp.zeros((), jnp.int32))
    r = np.random.default_rng([semente, 7])
    pares = np.flatnonzero(treino[:-1] & treino[1:] & (ep[1:] == ep[:-1]))
    t0, custos, feitos = time.time(), [], 0
    if guardar and Path(guardar).exists():
        g = np.load(guardar)
        custos, feitos = g["custos"].tolist(), int(g["feitos"])
        est = jax.tree.unflatten(jax.tree.structure(est), [jnp.asarray(g[f"e{n}"]) for n in range(len(jax.tree.leaves(est)))])
        print(f"encoder {semente}: continua do passo {feitos}", flush=True)
    for k in range(passos):
        i = pares[r.integers(0, len(pares), LOTE_ENCODER)]
        ver = r.random((LOTE_ENCODER, GRADE * GRADE)).argsort(1) < round(VISTO * GRADE * GRADE)
        if k < feitos:                        # já foi: só o sorteio precisa andar
            continue
        est, c = passo(est, ims[i], ims[i + 1], a[i], ver, passos)
        if k % 50 == 0:
            custos.append(float(c))
        if guardar and (k + 1) % cada == 0:
            novo = Path(f"{guardar}.novo.npz")
            np.savez(novo, custos=custos, feitos=k + 1, **{f"e{n}": np.asarray(v) for n, v in enumerate(jax.tree.leaves(est))})
            novo.replace(guardar)
            print(f"encoder {semente}: {k + 1} de {passos} passos, custo {custos[-1]:.3f}, {time.time() - t0:.0f} s", flush=True)
    tudo = np.ones((LOTE_ENCODER, GRADE * GRADE), bool)
    z = np.empty((len(ims), GRADE * GRADE, DIM), np.float32)
    for i in range(0, len(ims), LOTE_ENCODER):
        j = np.minimum(np.arange(i, i + LOTE_ENCODER), len(ims) - 1)
        z[j] = np.asarray(codificar(est[1], ims[j], tudo))
    pesos = b"".join(np.asarray(p).tobytes() for p in jax.tree.leaves(est[1]))
    print(f"encoder {semente}: custo {custos[0]:.3f} -> {np.mean(custos[-5:]):.3f}, {time.time() - t0:.0f} s", flush=True)
    return z, hashlib.sha256(pesos).hexdigest()


def encoders(quadros, saida, passos, partes):
    q = np.load(quadros)
    ims, ep, parte = q["ims"], q["ep"], parte_de(q["ep"])
    a = 2.0 * q["acao"] / TELA - 1.0
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    for p in partes:
        z, pesos = treinar_encoder(ims, a, ep, parte != p, p, passos, guardar=saida / f"andamento{p}.npz")
        np.savez(saida / f"parte{p}.npz", z=z, a=a, ep=ep, parte=parte, teste=parte == p, mexeu=bloco_mexeu(ims, q["estado"], ep),
                 estado=q["estado"], pesos=pesos, licenca=q["licenca"], versao=q["versao"])


# ── validade ────────────────────────────────────────────────────────────────


def sonda(z, y, teste):
    """Distância mediana, em teste, entre `y` e uma conta linear sobre o latente."""
    f = np.c_[z.reshape(len(z), -1), np.ones(len(z))].astype(np.float64)
    A, b = f[~teste], y[~teste].astype(np.float64)
    w = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(f.shape[1]), A.T @ (b - b.mean(0)))
    return float(np.median(np.linalg.norm(f[teste] @ w + b.mean(0) - y[teste], axis=1)))


def conferir_no_banco(jepadb, z, pesos):
    """O `check_epoch` do próprio JEPADB, pela rede, com um cliente Flight qualquer."""
    import pyarrow as pa
    import pyarrow.flight as fl
    with tempfile.TemporaryDirectory() as tmp:
        pasta = Path(tmp) / "banco"
        p = subprocess.Popen([jepadb, "serve", pasta, "--listen", "127.0.0.1:0"], stdout=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if (pasta / "endpoint").exists():
                    break
                time.sleep(0.05)
            c = fl.connect((pasta / "endpoint").read_text().strip())
            op = fl.FlightCallOptions(headers=[(b"authorization", b"Bearer " + (pasta / "token").read_bytes().strip())])
            e = {"v": 1, "name": "pusht", "dim": DIM, "grid": [GRADE, GRADE], "dtype": "f32", "preprocess_sha256": "0" * 64,
                 "normalization": "layer_norm", "context_encoder": {"weights_sha256": str(pesos), "license": "nossa"}}
            e = json.loads(next(iter(c.do_action(fl.Action("register_epoch", json.dumps(e).encode()), op))).body.to_pybytes())
            n = len(z)
            b = pa.record_batch({
                "step_index": pa.array(np.arange(n, dtype=np.uint32)), "ts_capture_us": pa.array(np.arange(n)),
                "patches": pa.FixedSizeListArray.from_arrays(pa.array(z.reshape(-1)), z[0].size)})
            d = fl.FlightDescriptor.for_command(json.dumps({"v": 1, "op": "check_epoch", "epoch": e["epoch"]}))
            w, r = c.do_put(d, b.schema, op)
            w.write_batch(b)
            w.done_writing()
            r = json.loads(r.read().to_pybytes())
            w.close()
            return r["check"]
        finally:
            p.terminate()
            p.wait()


def validar(quadros, latentes, jepadb):
    ok = True
    for p in range(PARTES):
        d = np.load(Path(latentes) / f"parte{p}.npz")
        te = np.flatnonzero(d["teste"])
        amostra = d["z"][te[np.linspace(0, len(te) - 1, min(len(te), 2000)).astype(int)]]
        c = conferir_no_banco(jepadb, amostra, d["pesos"])
        longe = sonda(d["z"], d["estado"] * LADO / TELA, d["teste"])
        ok &= c["passed"] and longe < PATCH / 2
        print(f"parte {p}: check_epoch {'passou' if c['passed'] else 'NÃO passou ' + c['note']}; empurrador achado a {longe:.1f} pixels; "
              f"o bloco se mexe em {100 * d['mexeu'].mean():.1f} % das transições")
    print("condições 1 e 2:", "valem" if ok else "NÃO valem: o resultado seria inconclusivo")
    return ok


# ── comparação ──────────────────────────────────────────────────────────────


class DadosPushT:
    """A mesma cara dos dados do primeiro experimento."""

    def __init__(self, caminho, piloto=False):
        q = np.load(caminho)
        self.fonte = {k: str(q[k]) for k in ("licenca", "versao")}
        n = len(q["ep"])
        self.z, self.a, self.traj = q["z"].reshape(n, -1), q["a"].astype(np.float32), q["ep"]
        self.d = self.z.shape[1]
        muda = np.flatnonzero(np.r_[self.traj[1:] != self.traj[:-1], True])
        self.fim = np.repeat(muda, np.diff(np.r_[-1, muda]))
        tem = np.arange(n) < self.fim
        teste, treino = q["teste"], ~q["teste"]
        if piloto:                            # escolhe sem olhar o teste: separa outra parte do treino
            teste = q["parte"] == (q["parte"][teste][0] + 1) % PARTES
            treino = treino & ~teste
        self.treino, self.teste = np.flatnonzero(tem & treino), np.flatnonzero(tem & teste)
        self.etapa, self.ruido, self.contato = np.zeros(n, int), np.zeros(n, bool), q["mexeu"]


def cenario(latentes, parte, epocas, piloto=False):
    return {"nome": f"parte{parte}-{epocas}", "epocas": epocas, "etapas": 1, "latentes": str(Path(latentes).resolve()),
            "parte": parte, "piloto": piloto}


def operario():
    jx, prontos = x.preparar_jax(), {}
    for linha in sys.stdin:
        cen, s, lr, o, b, bracos = json.loads(linha)
        qual = (Path(cen["latentes"]) / f"parte{cen['parte']}.npz", cen["piloto"])
        if qual not in prontos:
            prontos = {qual: DadosPushT(*qual)}
        # a semente muda com a parte: senão as redes começariam iguais nas cinco
        l = x.rodar(cen, 1000 * cen["parte"] + s, lr, o, b, tuple(bracos), jx, prontos[qual])
        print(json.dumps({**l, **prontos[qual].fonte, "semente": s, "parte": cen["parte"], "epocas": cen["epocas"]}),
              flush=True)


EPOCAS = (10, 30)


def piloto(latentes, saida):
    sems = x.PILOTO_SEMENTES
    x.em_paralelo([(cenario(latentes, 0, n, True), s, lr, 0.0, 0.0, ("A",)) for s in sems for lr in x.TAXAS for n in EPOCAS], saida, __file__)
    ls = x.ler([saida])
    media = lambda b, **k: float(np.mean([x.principal(l, b) for l in ls if all(l[c] == v for c, v in k.items())]))
    a = {(lr, n): media("A", lr=lr, epocas=n, omega=0.0) for lr in x.TAXAS for n in EPOCAS}
    lr, n = min(a, key=a.get)
    x.em_paralelo([(cenario(latentes, 0, n, True), s, lr, o, b, ("C",)) for s in sems for o, b in x.GRADE], saida, __file__)
    ls = x.ler([saida])
    c = {(o, b): media("C", lr=lr, epocas=n, omega=o, beta=b) for o, b in x.GRADE}
    o, b = min(c, key=c.get)
    print("erro de A por (taxa, passadas):", {k: round(v, 5) for k, v in a.items()})
    print("erro de C por (omega, beta):", {k: round(v, 5) for k, v in c.items()})
    esc = {"lr": lr, "epocas": n, "omega": o, "beta": b}
    print("escolhido:", esc)
    Path(saida).with_name("pusht-escolha.json").write_text(json.dumps(esc) + "\n")


def comparar(latentes, saida):
    e = json.loads(Path(saida).with_name("pusht-escolha.json").read_text())
    x.em_paralelo([(cenario(latentes, p, e["epocas"]), s, e["lr"], e["omega"], e["beta"], x.BRACOS)
                   for s in SEMENTES for p in range(PARTES)], saida, __file__)


def relatar(arquivo):
    ls = x.ler([arquivo], x.BRACOS)
    print(f"Conjunto na versão {ls[0]['versao']}, licença {ls[0]['licenca']}.")
    partes = sorted({l["parte"] for l in ls})
    pct = lambda v: f"{100 * v:+.1f} %".replace(".", ",")
    por_parte = lambda f: [np.mean([f(l) for l in ls if l["parte"] == p]) for p in partes]
    med = {b: float(np.mean(por_parte(lambda l: x.principal(l, b)))) for b in x.BRACOS}
    melhor = min("AB", key=med.get)
    copia8 = np.mean(por_parte(lambda l: l["copia"]["tudo"][2]))
    a8 = np.mean(por_parte(lambda l: l["erro"]["A"]["tudo"][2]))
    print(f"{len(ls)} rodadas em {len(partes)} partes. O intervalo sai das médias por parte.")
    print(f"Condição 3: A erra {pct(a8 / copia8 - 1)} em relação a copiar, em 8 passos: {'vale' if a8 <= 0.8 * copia8 else 'NÃO vale'}\n")
    print("| Braço | 1 passo | 4 passos | 8 passos | Média | Ganho na principal | Ganho nas difíceis | Ganho com o bloco em movimento |")
    print("|---|---|---|---|---|---|---|---|")
    for b in x.BRACOS:
        if b == "juiz":
            continue
        e = [np.mean(por_parte(lambda l: l["erro"][b]["tudo"][k])) for k in range(3)]
        cols = []
        for g in ("tudo", "dificeis", "contato"):
            if b == melhor:
                cols.append("referência")
                continue
            m, lo, hi = x.intervalo(por_parte(lambda l: 1 - x.principal(l, b, g) / x.principal(l, melhor, g)))
            cols.append(f"{pct(m)} ({pct(lo)} a {pct(hi)})")
        nome = "oráculo aproximado (bloco em movimento)" if b == "oraculo" else x.NOMES[b]
        print(f"| {b} {nome} | {e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} | {np.mean(e):.4f} | " + " | ".join(cols) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    for nome, args in (("preparar", ["pasta"]), ("encoder", ["quadros"]), ("validar", ["quadros", "latentes"]),
                       ("piloto", ["latentes"]), ("rodar", ["latentes"]), ("relatar", ["arquivo"]), ("operario", [])):
        c = s.add_parser(nome)
        for a in args:
            c.add_argument(a)
        if nome in ("preparar", "encoder", "piloto", "rodar"):
            c.add_argument("--saida", required=True)
        if nome == "preparar":
            c.add_argument("--licenca", required=True, help="a que se leu na página do conjunto")
            c.add_argument("--versao", required=True, help="o commit do conjunto que foi baixado")
        if nome == "encoder":
            c.add_argument("--passos", type=int, default=PASSOS_ENCODER)
            c.add_argument("--partes", type=lambda s: [int(p) for p in s.split(",")], default=range(PARTES),
                           help="quais divisões; uma por processo aproveita melhor os núcleos")
        if nome == "validar":
            c.add_argument("--jepadb", default=str(x.RAIZ / "target/release/jepadb"))
    a = p.parse_args()
    if a.cmd == "preparar":
        preparar(a.pasta, a.saida, a.licenca, a.versao)
    elif a.cmd == "encoder":
        encoders(a.quadros, a.saida, a.passos, a.partes)
    elif a.cmd == "validar":
        sys.exit(0 if validar(a.quadros, a.latentes, a.jepadb) else 1)
    elif a.cmd == "piloto":
        piloto(a.latentes, a.saida)
    elif a.cmd == "rodar":
        comparar(a.latentes, a.saida)
    elif a.cmd == "relatar":
        relatar(a.arquivo)
    else:
        operario()


if __name__ == "__main__":
    main()
