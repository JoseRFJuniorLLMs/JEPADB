#!/usr/bin/env python3
"""Experimento de valor da SPEC-010, com dado sintético. O desenho está em PLANO.md.

    python3 experimento.py rodar --cenario referencia --sementes 1-20 --saida resultados/bruto.jsonl
    python3 experimento.py piloto --saida resultados/piloto.jsonl
    python3 experimento.py relatar resultados/bruto.jsonl

Precisa de numpy, jax e do gerador: cargo build --release -p jepa-testkit
"""
import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "target/release/jepa-sintetico"

# ── o que está fixado no plano ──────────────────────────────────────────────

LOTE = 64
MEMBROS = 3               # o modelo é a média de 3 redes; a discordância é a incerteza
OCULTA = 256
PERDA = "l1"
HORIZONTES = (1, 4, 8)
REAVALIACOES = 8          # quantas vezes a tabela de prioridades é refeita
# O sorteio de C é o da crate jepa-replay, ramo replay-busca, commit f601dcf.
COTAS = (32, 19, 13)      # prioridade, recentes, todo o histórico: 50/30/20 de 64
RECENTES = 0.20           # os 20 % mais novos
PISO = 0.01               # prioridade mínima, como fração do teto
QUANTIL = 0.99            # valor acima deste quantil vale o mesmo que ele
TETO_FONTE = 4.0          # na parte de prioridade, uma fonte leva no máximo 4 vezes a fatia uniforme
TESTE = 0.20              # fração das trajetórias

BRACOS = ("A", "B", "C", "D", "E", "A+", "oraculo", "juiz")
NOMES = {
    "A": "uniforme",
    "B": "uniforme por trajetória",
    "C": "JEPADB",
    "D": "JEPADB sem o peso",
    "E": "só surpresa",
    "A+": "uniforme com a conta de C",
    "oraculo": "oráculo (sabe onde há contato)",
    "juiz": "uniforme, outra semente: só escolhe as transições difíceis",
}

BASE = {"trajetorias": 1000, "procura": 0.15, "vazias": 0.0, "ruido": 0.10, "etapas": 1, "epocas": 4}
CENARIOS = {
    "referencia": {},
    "contato_raro": {"vazias": 0.8},
    "contato_comum": {"procura": 1.0},
    "sem_ruido": {"ruido": 0.0},
    "muito_ruido": {"ruido": 0.3},
    "orcamento_curto": {"epocas": 1},
    "orcamento_longo": {"epocas": 16},
    "acervo_cresce": {"etapas": 4},
}


# ── dados ───────────────────────────────────────────────────────────────────


class Dados:
    """Transições z[t], a[t] -> z[t+1], com a parte de teste separada por trajetória."""

    def __init__(self, cen, semente):
        pasta = Path(tempfile.mkdtemp(prefix="jepa-valor-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None))
        try:
            subprocess.run(
                [GERADOR, pasta, "--semente", str(semente), "--trajetorias", str(cen["trajetorias"]),
                 "--procura", str(cen["procura"]), "--vazias", str(cen["vazias"]), "--ruido", str(cen["ruido"]),
                 "--etapas", str(cen["etapas"])], check=True)
            m = json.loads((pasta / "mundo.json").read_text())
            n, d = m["passos"], m["grade"][0] * m["grade"][1] * m["dim"]
            self.z = np.fromfile(pasta / "z.f32", "<f4").reshape(n, d)
            self.a = np.fromfile(pasta / "acao.f32", "<f4").reshape(n, m["acao"])
            ini = np.fromfile(pasta / "inicio.u32", "<u4").astype(np.int64)
            v = np.fromfile(pasta / "verdade.u8", "u1")
            etapa = np.fromfile(pasta / "etapa.u8", "u1")
        finally:
            shutil.rmtree(pasta)
        self.d = d
        nt = len(ini) - 1
        traj = np.repeat(np.arange(nt), np.diff(ini))
        ultimo = ini[1:] - 1
        r = np.random.default_rng([semente, 1])
        teste = np.zeros(nt, bool)
        teste[r.choice(nt, round(TESTE * nt), replace=False)] = True
        tem_proximo = np.ones(n, bool)
        tem_proximo[ultimo] = False
        self.treino = np.flatnonzero(tem_proximo & ~teste[traj])     # em ordem de chegada
        self.teste = np.flatnonzero(tem_proximo & teste[traj])
        self.fim = ultimo[traj]                                      # último passo da trajetória
        self.traj = traj
        self.etapa = etapa[traj]
        self.contato = np.zeros(n, bool)                             # a transição t -> t+1 tem contato
        self.contato[:-1] = (v[1:] & 7) > 0
        self.contato[ultimo] = False
        self.ruido = (v & 8) > 0


# ── modelo ──────────────────────────────────────────────────────────────────


def preparar_jax():
    import jax
    import jax.numpy as jnp

    def rede(p, x):
        h = jax.nn.gelu(x @ p[0] + p[1])
        h = jax.nn.gelu(h @ p[2] + p[3])
        return h @ p[4] + p[5]

    def prever(ps, z, a):
        """Uma previsão por membro: (membros, lote, d)."""
        x = jnp.concatenate([z, 2.0 * a], -1)
        return z[None] + jax.vmap(rede, (0, None))(ps, x)

    def custo(ps, z, a, alvo, w):
        e = prever(ps, z, a) - alvo[None]
        erro = jnp.abs(e) if PERDA == "l1" else e * e                # L1, como no V-JEPA
        return jnp.sum(jnp.mean(w[None] * jnp.mean(erro, -1), 1))    # cada membro tem a sua perda

    def passo(est, i, w, z, a, lr, total):
        ps, m, v, t = est
        lr = lr * 0.5 * (1 + jnp.cos(jnp.pi * jnp.minimum(t / total, 1.0)))    # cai até zero no fim
        g = jax.grad(custo)(ps, z[i], a[i], z[i + 1], w)
        t = t + 1
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
        ps = jax.tree.map(
            lambda p, m, v: p - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8), ps, m, v)
        return (ps, m, v, t), None

    @partial(jax.jit)
    def treinar(est, idx, w, z, a, lr, total):
        """Vários passos de vários braços ao mesmo tempo. idx e w: (braço, passo, lote)."""
        def um(est, idx, w, total):
            return jax.lax.scan(lambda e, iw: passo(e, iw[0], iw[1], z, a, lr, total), est, (idx, w))[0]
        return jax.vmap(um)(est, idx, w, total)

    def iniciar(chave, d, da):
        def um(k):
            ks = jax.random.split(k, 3)
            lin = lambda k, n, m, g: (g * jax.random.normal(k, (n, m)) / np.sqrt(n), jnp.zeros(m))
            return (*lin(ks[0], d + da, OCULTA, 1.4), *lin(ks[1], OCULTA, OCULTA, 1.4), *lin(ks[2], OCULTA, d, 0.1))
        ps = jax.vmap(um)(jax.random.split(chave, MEMBROS))
        zero = jax.tree.map(jnp.zeros_like, ps)
        return ps, zero, jax.tree.map(jnp.zeros_like, ps), jnp.zeros((), jnp.int32)

    @jax.jit
    def sinais(ps, z, a, alvo):
        """Surpresa e incerteza de cada transição, relativas à norma do alvo."""
        p = prever(ps, z, a)
        m = p.mean(0)
        nz = jnp.sum(alvo * alvo, -1) + 1e-12
        return (jnp.sqrt(jnp.sum((alvo - m) ** 2, -1) / nz),
                jnp.sqrt(jnp.mean(jnp.sum((p - m[None]) ** 2, -1), 0) / nz))

    @jax.jit
    def rollout(ps, z0, acoes):
        """Previsões de 1 a H passos, realimentando a média. acoes: (H, lote, da)."""
        def um(z, a):
            z = prever(ps, z, a).mean(0)
            return z, z
        return jax.lax.scan(um, z0, acoes)[1]

    return jax, jnp, iniciar, treinar, sinais, rollout


def em_pedacos(f, n, tam=4096):
    """Chama f(i, j) em pedaços do mesmo tamanho, para o jax compilar uma vez só."""
    return [f(i, min(i + tam, n)) for i in range(0, n, tam)]


# ── sorteio ─────────────────────────────────────────────────────────────────


def limitar_fontes(p, traj):
    """Nenhuma fonte (aqui, trajetória) passa de TETO_FONTE vezes a fatia que teria no sorteio uniforme."""
    fontes, onde, passos = np.unique(traj, return_inverse=True, return_counts=True)
    massa, fatia = np.bincount(onde, p), passos / len(p)
    livre, lugar, escala = massa.sum(), 1.0, np.ones(len(fontes))
    presas = []
    for f in np.argsort(-massa / fatia)[: len(fontes) - 1]:
        if massa[f] <= TETO_FONTE * fatia[f] * livre / lugar:
            break
        livre -= massa[f]
        lugar -= TETO_FONTE * fatia[f]
        presas.append(f)
    for f in presas:
        escala[f] = TETO_FONTE * fatia[f] * livre / lugar / massa[f]
    return p * escala[onde]


class Sorteio:
    """Um braço: devolve índices (do vetor de passos) e pesos para `k` lotes."""

    def __init__(self, braco, dados, semente, omega, beta):
        self.b, self.dd, self.omega, self.beta = braco, dados, omega, beta
        self.r = np.random.default_rng([semente, 2, BRACOS.index(braco)])

    def prioridade(self, vivos, sinal):
        """Chance de cada transição na parte de prioridade."""
        s, u = (x[vivos].astype(np.float64) for x in sinal)
        if self.b == "E":                    # o caso ingênuo: só surpresa, sem teto nenhum
            p = s / s.max() + 1e-4
            return p / p.sum()
        v = s * u
        teto = np.quantile(v, QUANTIL, method="higher")
        p = (np.minimum(v / teto, 1.0) + PISO) ** self.omega
        p = limitar_fontes(p, self.dd.traj[vivos])
        return p / p.sum()

    def lotes(self, vivos, k, sinal):
        d, r, n = self.dd, self.r, len(vivos)
        um = np.ones((k, LOTE), np.float32)
        uniforme = lambda q: vivos[r.integers(0, n, (k, q))]
        if self.b in ("A", "A+", "juiz"):
            return uniforme(LOTE), um
        if self.b == "B":
            t = d.traj[vivos]
            ini = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
            tam = np.diff(np.r_[ini, n])
            qual = r.integers(0, len(ini), (k, LOTE))
            return vivos[ini[qual] + (r.random((k, LOTE)) * tam[qual]).astype(np.int64)], um
        if self.b == "oraculo":
            c = vivos[d.contato[vivos]]
            if not len(c):
                return uniforme(LOTE), um
            return np.concatenate([c[r.integers(0, len(c), (k, LOTE // 2))], uniforme(LOTE - LOTE // 2)], 1), um
        if sinal is None:                    # começo: ninguém foi avaliado ainda
            return uniforme(LOTE), um
        p = self.prioridade(vivos, sinal)
        cdf = np.cumsum(p)
        por_prioridade = lambda q: np.minimum(np.searchsorted(cdf, r.random((k, q)) * cdf[-1]), n - 1)
        if self.b == "E":
            return vivos[por_prioridade(LOTE)], um
        corte = n - max(1, round(RECENTES * n))
        pos = np.concatenate([por_prioridade(COTAS[0]),
                              r.integers(corte, n, (k, COTAS[1])),
                              r.integers(0, n, (k, COTAS[2]))], 1)
        # a chance de verdade é a da mistura inteira; com a parte uniforme, nenhum peso passa de 5
        c0, c1, c2 = (c / LOTE for c in COTAS)
        q = c0 * p + c2 / n
        q[corte:] += c1 / (n - corte)
        w = (1.0 / (n * q)) ** (0.0 if self.b == "D" else self.beta)
        w /= (q * w).sum()                   # o passo de aprendizado médio fica igual ao dos outros braços
        return vivos[pos], w[pos].astype(np.float32)


# ── uma execução: um mundo, todos os braços ─────────────────────────────────


def rodar(cen, semente, lr, omega, beta, bracos=BRACOS, jx=None, dados=None, sorteio=Sorteio):
    jax, jnp, iniciar, treinar, sinais, rollout = jx or preparar_jax()
    t0 = time.time()
    d = dados or Dados(cen, semente)
    z, a = jnp.asarray(d.z), jnp.asarray(d.a)
    passos = round(cen["epocas"] * len(d.treino) / LOTE)
    fases = REAVALIACOES + 1                 # a primeira fase é uniforme para todos
    por_fase = passos // fases
    usa_sinal = [b for b in bracos if b in "CDE"]
    # A+ gasta em amostras o que C gasta reavaliando: só ida custa 1/3 de ida e volta
    extra = round(REAVALIACOES * len(d.treino) / 3 / LOTE) // fases

    total = jnp.asarray([(por_fase + (extra if b == "A+" else 0)) * fases for b in bracos], jnp.float32)
    chave = jax.random.key(semente)
    est = [iniciar(chave if b != "juiz" else jax.random.fold_in(chave, 1), d.d, d.a.shape[1]) for b in bracos]
    est = jax.tree.map(lambda *x: jnp.stack(x), *est)
    sorteios = {b: sorteio(b, d, semente, omega, beta) for b in bracos}
    sinal = {b: None for b in bracos}
    etapas = cen["etapas"]
    t_sinais = 0.0
    for f in range(fases):
        vivos = d.treino if etapas == 1 else d.treino[d.etapa[d.treino] <= f * etapas // fases]
        if f and usa_sinal:
            ti = time.time()
            for b in usa_sinal:
                ps = jax.tree.map(lambda x: x[bracos.index(b)], est[0])
                s, u = np.zeros((2, len(d.z)), np.float32)
                def um(i, j):
                    v = vivos[i:j]
                    cheio = np.resize(v, 4096)
                    x = sinais(ps, z[cheio], a[cheio], z[cheio + 1])
                    s[v], u[v] = np.asarray(x[0])[: j - i], np.asarray(x[1])[: j - i]
                em_pedacos(um, len(vivos))
                sinal[b] = (s, u)
            t_sinais += time.time() - ti
        k = por_fase
        lotes = [sorteios[b].lotes(vivos, k, sinal[b]) for b in bracos]
        est = treinar(est, jnp.asarray(np.stack([i for i, _ in lotes])), jnp.asarray(np.stack([w for _, w in lotes])),
                      z, a, lr, total)
        if "A+" in bracos and extra:
            n = bracos.index("A+")
            i, w = sorteios["A+"].lotes(vivos, extra, None)
            so = treinar(jax.tree.map(lambda x: x[n : n + 1], est), jnp.asarray(i[None]), jnp.asarray(w[None]),
                         z, a, lr, total[n : n + 1])
            est = jax.tree.map(lambda x, y: x.at[n].set(y[0]), est, so)
    jax.block_until_ready(est)
    t_treino = time.time() - t0

    # ── avaliação: erro relativo de 1, 4 e 8 passos, em toda a parte de teste
    H = max(HORIZONTES)
    zn = np.maximum((d.z**2).sum(1), 1e-12)
    te = d.teste
    idx = te[:, None] + np.arange(H)
    vale = idx < d.fim[te][:, None]          # o passo t+h existe?
    idx = np.minimum(idx, d.fim[te][:, None])
    erros = {}
    for n, b in enumerate(bracos):
        ps = jax.tree.map(lambda x: x[n], est[0])
        e = np.full((len(te), H), np.nan, np.float32)
        def um(i, j):
            cheio = np.resize(np.arange(i, j), 4096)
            p = rollout(ps, z[te[cheio]], a[idx[cheio]].swapaxes(0, 1))
            alvo = idx[cheio] + 1
            dif = jnp.sum((p.swapaxes(0, 1) - z[np.minimum(alvo, len(d.z) - 1)]) ** 2, -1)
            e[i:j] = np.sqrt(np.asarray(dif)[: j - i] / zn[np.minimum(alvo, len(d.z) - 1)][: j - i])
        em_pedacos(um, len(te))
        e[~vale] = np.nan
        erros[b] = e
    copia = np.stack([np.sqrt(((d.z[np.minimum(te + h, d.fim[te])] - d.z[te]) ** 2).sum(1)
                              / zn[np.minimum(te + h, d.fim[te])]) for h in HORIZONTES], 1)
    copia[np.stack([te + h > d.fim[te] for h in HORIZONTES], 1)] = np.nan

    limpo = ~d.ruido[te]
    grupos = {"tudo": np.ones(len(te), bool), "sem_ruido": limpo, "contato": limpo & d.contato[te]}
    if "juiz" in bracos:
        ej = erros["juiz"][:, 0]
        grupos["dificeis"] = limpo & (ej >= np.quantile(ej[limpo], 0.90))
    linha = {
        "cenario": cen["nome"], "semente": semente, "lr": lr, "omega": omega, "beta": beta,
        "treino": len(d.treino), "teste": len(te), "passos": por_fase * fases, "passos_A+": (por_fase + extra) * fases,
        "contato_treino": float(d.contato[d.treino].mean()), "ruido_treino": float(d.ruido[d.treino].mean()),
        "s_total": round(time.time() - t0, 1), "s_treino": round(t_treino, 1), "s_sinais": round(t_sinais, 1),
        "erro": {b: {g: [float(np.nanmean(erros[b][m][:, h - 1])) for h in HORIZONTES] for g, m in grupos.items()}
                 for b in bracos},
        # previsões que saíram do mundo: a realimentação cresce sozinha, e uma só muda a média
        "disparou": {b: int((erros[b] > 2).any(1).sum()) for b in bracos},
        "copia": {g: [float(np.nanmean(copia[m][:, k])) for k in range(len(HORIZONTES))] for g, m in grupos.items()},
    }
    return linha


def cenario(nome):
    return {**BASE, **CENARIOS[nome], "nome": nome}


def sementes(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def maquina():
    import jax
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    versao = subprocess.run(["git", "-C", RAIZ, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"cpu": cpu, "nucleos": os.cpu_count(), "so": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "jax": jax.__version__, "commit": versao, "comando": " ".join(sys.argv)}


# ── comandos ────────────────────────────────────────────────────────────────

PILOTO_SEMENTES = (9001, 9002, 9003)
TAXAS = (3e-4, 1e-3, 3e-3)
GRADE = [(o, b) for o in (0.6, 1.0) for b in (0.4, 0.7, 1.0)]
SEMENTES = {"referencia": range(1, 21)}


def trabalhos_rodar(cen, sems, esc):
    nomes = list(CENARIOS) if cen == "todos" else cen.split(",")
    for n in nomes:
        for s in sems or SEMENTES.get(n, range(1, 11)):
            yield cenario(n), s, esc["lr"], esc["omega"], esc["beta"], BRACOS


def operario(args):
    jx = preparar_jax()
    for linha in sys.stdin:
        cen, s, lr, o, b, bracos = json.loads(linha)
        print(json.dumps(rodar(cen, s, lr, o, b, tuple(bracos), jx)), flush=True)


def em_paralelo(trabalhos, saida, programa=__file__):
    """Um processo por núcleo, cada um com um fio só. Pula o que já está em `saida`."""
    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    chave = lambda l: (l["cenario"], l["semente"], l["lr"], l["omega"], l["beta"])
    prontos = set()
    if saida.exists():
        prontos = {chave(json.loads(l)) for l in saida.read_text().splitlines() if '"erro"' in l}
    fila = [t for t in trabalhos if (t[0]["nome"], t[1], t[2], t[3], t[4]) not in prontos]
    print(f"{len(fila)} execuções a fazer, {len(prontos)} prontas", file=sys.stderr)
    import queue
    import threading
    q = queue.SimpleQueue()
    for t in fila:
        q.put(t)
    trava = threading.Lock()
    amb = {**os.environ, "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with saida.open("a") as f:
        f.write(json.dumps({"maquina": maquina()}) + "\n")

        def cuidar(nucleo):
            cmd = [sys.executable, programa, "operario"]
            if shutil.which("taskset"):
                cmd = ["taskset", "-c", str(nucleo)] + cmd
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=amb)
            while True:
                try:
                    t = q.get_nowait()
                except queue.Empty:
                    break
                p.stdin.write(json.dumps(t) + "\n")
                p.stdin.flush()
                l = p.stdout.readline()
                if not l:
                    paradas.append(t)
                    break
                with trava:
                    f.write(l)
                    f.flush()
            p.stdin.close()
            p.wait()

        paradas = []
        ts = [threading.Thread(target=cuidar, args=(n,)) for n in range(os.cpu_count())]
        [t.start() for t in ts]
        [t.join() for t in ts]
    # com uma a menos, o piloto escolheria e o relato faria a média sem avisar
    if paradas:
        raise SystemExit(f"execuções que pararam no meio: {paradas}")


ORIGEM = ("cpu", "nucleos", "so", "python", "numpy", "jax", "commit", "comando")


def conferir(linhas, bracos=None):
    """Resultado que não diz de onde veio não vira relatório (JEPA-0010-R2). Devolve as máquinas."""
    maquinas = []
    for n, l in enumerate(linhas, 1):
        if "maquina" in l:
            falta = [k for k in ORIGEM if not l["maquina"].get(k)]
            maquinas.append(l["maquina"])
        else:
            falta = [k for k in ("cenario", "semente", "erro", "copia") if k not in l]
            falta += [f"o braço {b}" for b in bracos or () if b not in l.get("erro", {})]
            if not maquinas:
                falta.append("a máquina em que rodou")
        if falta:
            raise SystemExit(f"linha {n} do resultado: falta {', '.join(falta)}")
    return maquinas


def ler(caminhos, bracos=None):
    todas = []
    for c in caminhos:
        linhas = [json.loads(l) for l in Path(c).read_text().splitlines()]
        for m in conferir(linhas, bracos):
            if bracos:
                print("Medido em " + "; ".join(f"{k}: {m[k]}" for k in ORIGEM) + ".")
        todas += [l for l in linhas if "erro" in l]
    return todas


def principal(l, b, g="tudo"):
    return float(np.mean(l["erro"][b][g]))


def piloto(saida):
    ref = cenario("referencia")
    em_paralelo([(ref, s, lr, 0.0, 0.0, ("A",)) for s in PILOTO_SEMENTES for lr in TAXAS], saida)
    ls = ler([saida])
    media = lambda b, **k: float(np.mean([principal(l, b) for l in ls if all(l[x] == y for x, y in k.items())]))
    taxas = {lr: media("A", lr=lr, omega=0.0) for lr in TAXAS}
    lr = min(taxas, key=taxas.get)
    em_paralelo([(ref, s, lr, o, b, ("C",)) for s in PILOTO_SEMENTES for o, b in GRADE], saida)
    ls = ler([saida])
    grade = {(o, b): media("C", lr=lr, omega=o, beta=b) for o, b in GRADE}
    o, b = min(grade, key=grade.get)
    esc = {"lr": lr, "omega": o, "beta": b}
    print("erro de A por taxa:", {k: round(v, 5) for k, v in taxas.items()})
    print("erro de C por (omega, beta):", {k: round(v, 5) for k, v in grade.items()})
    print("escolhido:", esc)
    (Path(saida).parent / "escolha.json").write_text(json.dumps(esc) + "\n")


T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 14: 2.145, 19: 2.093, 29: 2.045}


def intervalo(x):
    x = np.asarray(x)
    n = len(x)
    if n < 3:
        return float(x.mean()), float("nan"), float("nan")
    t = T95[max(k for k in T95 if k <= n - 1)]
    m, e = x.mean(), t * x.std(ddof=1) / math.sqrt(n)
    return float(m), float(m - e), float(m + e)


def relatar(caminhos):
    ls = ler(caminhos, BRACOS)
    pct = lambda x: f"{100 * x:+.1f} %".replace(".", ",")
    for nome in [c for c in CENARIOS if any(l["cenario"] == c for l in ls)]:
        g = sorted((l for l in ls if l["cenario"] == nome), key=lambda l: l["semente"])
        print(f"\n### {nome}: {len(g)} sementes\n")
        print(f"Treino: {np.mean([l['treino'] for l in g]):.0f} transições, contato em "
              f"{100 * np.mean([l['contato_treino'] for l in g]):.1f} %, {np.mean([l['passos'] for l in g]):.0f} lotes de {LOTE}.\n")
        med = {b: float(np.mean([principal(l, b) for l in g])) for b in BRACOS}
        melhor = min("AB", key=med.get)
        print("| Braço | 1 passo | 4 passos | 8 passos | Média | Ganho na principal | Ganho nas difíceis | Ganho sem ruído | Ganho nos contatos |")
        print("|---|---|---|---|---|---|---|---|---|")
        cop = np.mean([l["copia"]["tudo"] for l in g], 0)
        print(f"| cópia | {cop[0]:.4f} | {cop[1]:.4f} | {cop[2]:.4f} | {cop.mean():.4f} | | | | |")
        for b in BRACOS:
            if b == "juiz":
                continue
            e = np.mean([l["erro"][b]["tudo"] for l in g], 0)
            cols = []
            for gr in ("tudo", "dificeis", "sem_ruido", "contato"):
                if b == melhor:
                    cols.append("referência")
                    continue
                m, lo, hi = intervalo([1 - principal(l, b, gr) / principal(l, melhor, gr) for l in g])
                cols.append(f"{pct(m)} ({pct(lo)} a {pct(hi)})")
            print(f"| {b} {NOMES[b]} | {e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} | {e.mean():.4f} | " + " | ".join(cols) + " |")
        s = np.mean([[l["s_total"], l["s_sinais"]] for l in g], 0)
        print(f"\nReavaliar o acervo para C, D e E levou {s[1]:.1f} s dos {s[0]:.1f} s de cada execução.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("rodar")
    r.add_argument("--cenario", default="referencia", help="um nome, vários com vírgula, ou 'todos'")
    r.add_argument("--sementes", type=sementes)
    r.add_argument("--saida", required=True)
    s.add_parser("piloto").add_argument("--saida", required=True)
    s.add_parser("relatar").add_argument("arquivos", nargs="+")
    s.add_parser("operario")
    a = p.parse_args()
    if a.cmd == "rodar":
        esc = json.loads((Path(__file__).parent / "resultados/escolha.json").read_text())
        em_paralelo(list(trabalhos_rodar(a.cenario, a.sementes, esc)), a.saida)
    elif a.cmd == "piloto":
        piloto(a.saida)
    elif a.cmd == "relatar":
        relatar(a.arquivos)
    else:
        operario(a)


if __name__ == "__main__":
    main()
