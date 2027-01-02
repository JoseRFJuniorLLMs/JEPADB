#!/usr/bin/env python3
"""O experimento de valor repetido por dentro do banco. O desenho está em PLANO-BANCO.md.

    cargo build --release -p jepa-server -p jepa-testkit
    python3 pelo_banco.py rodar --sementes 1-20 --saida resultados/banco.jsonl
    python3 pelo_banco.py relatar resultados/banco.jsonl

Precisa de numpy, jax e pyarrow. O cliente é o de python/, lido direto da pasta.
"""
import argparse
import copy
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import experimento as x

sys.path.insert(0, str(x.RAIZ / "python"))
import jepadb  # noqa: E402

BRACOS = ("A", "C")
GRADE, DIM = (4, 4), 16
ROBOS = 20                                    # as fontes: cada trajetória é de um deles
MISTURA = (0.5, 0.3, 0.2)                     # a da política `jepadb`: prioridade, recentes, todos


class Banco:
    """O acervo de treino de um mundo, gravado em um `jepadb serve` só dele."""

    def __init__(self, d, semente, pasta):
        self.d, self.janelas = d, len(d.treino)
        self.db = jepadb.connect(pasta)
        z = d.z.reshape(len(d.z), GRADE[0] * GRADE[1], DIM)
        r = np.random.default_rng([semente, 3])
        self.ep = self.db.epoch(f"mundo sintetico {semente}".encode(), license="nossa", grid=GRADE, dim=DIM, dtype="f32",
                                reference=z[r.choice(d.treino, 256, replace=False)])
        t0 = time.time()
        self.onde = {}                        # trajetória no banco -> primeiro passo dela no arquivo
        for t in np.unique(d.traj[d.treino]):
            passos = np.flatnonzero(d.traj == t)
            with self.db.record(self.ep, f"robo-{t % ROBOS}", key=f"{t}") as g:
                for i in passos:
                    # a ação do arquivo é a que sai do passo; a do banco é a que chega
                    g.append(z[i], action=None if i == passos[0] else d.a[i - 1], ts=(i - passos[0]) * 100_000)
            self.onde[g.trajectory] = passos[0]
        self.s_gravar = time.time() - t0
        self.db.settle()
        self.saude = self.db.status()["steps_by_health"]
        for t, ini in self.onde.items():
            p = self.db.read(t, self.ep)
            fim = d.fim[ini] + 1
            igual(p.patches, z[ini:fim])
            igual(p.actions[1:], d.a[ini:fim - 1])

    def sorteio(self, braco, dados, semente, omega, beta):
        return SorteioNoBanco(self, braco, dados, semente, omega, beta)


def igual(veio, era):
    """Os mesmos bits, e não só valores próximos."""
    veio, era = np.ascontiguousarray(veio), np.ascontiguousarray(era).reshape(veio.shape)
    if veio.dtype != era.dtype or veio.tobytes() != era.tobytes():
        raise SystemExit("DEFEITO: o banco devolveu um tensor diferente do que foi gravado")


class SorteioNoBanco(x.Sorteio):
    """O mesmo papel de `experimento.Sorteio`, com os lotes vindo do servidor."""

    def __init__(self, banco, *args):
        super().__init__(*args)
        self.dd = copy.copy(self.dd)
        self.dd.traj = self.dd.traj % ROBOS   # o teto por fonte é por robô
        self.banco, self.semente, self.feitos, self.chance, self.recentes = banco, args[2], 0, 0.0, []

    def lotes(self, vivos, k, sinal):
        b, d = self.banco, self.dd
        mais = {}
        if sinal is not None:
            self.devolver(vivos, sinal)
            mais = {"policy": "jepadb", "omega": self.omega, "beta": self.beta,
                    "recent_windows": max(1, round(x.RECENTES * b.janelas))}
        idx, w, q = np.empty((k, x.LOTE), np.int64), np.empty((k, x.LOTE)), np.empty((k, x.LOTE))
        ultimo = self.feitos + k
        lotes = b.db.replay(b.ep, window=2, context=1, batch_size=x.LOTE, seed=self.semente, first=self.feitos,
                            batches=ultimo, **mais)
        for n, l in enumerate(lotes):
            i = np.array([b.onde[t] for t in l.trajectory.tolist()]) + l.first_step
            igual(l.patches[:, 0], d.z[i])
            igual(l.patches[:, 1], d.z[i + 1])
            igual(l.actions[:, 1], d.a[i])
            if not l.has_action[:, 1].all() or l.absent.any():
                raise SystemExit("DEFEITO: o lote diz que falta algo que foi gravado")
            idx[n], w[n], q[n] = i, l.weight, l.probability
        assert n == k - 1
        self.feitos, self.lote = ultimo, l
        if not np.isin(idx, vivos).all():
            raise SystemExit("DEFEITO: saiu uma janela que não é do treino")
        if sinal is None:
            esperada = np.full(idx.shape, 1 / b.janelas)
        else:
            esperada = self.formula(vivos, sinal, idx, q)
        self.chance = max(self.chance, float(np.abs(q / esperada - 1).max()))
        beta = 1.0 if sinal is None else self.beta
        certo = (1 / (b.janelas * q)) ** beta
        self.chance = max(self.chance, float(np.abs(w / certo - 1).max()))
        return idx, (w / w.mean()).astype(np.float32)

    def devolver(self, vivos, sinal):
        """Conta ao banco a surpresa e a incerteza de todo o acervo. Ficam no passo previsto."""
        b, d = self.banco, self.dd
        dona = {ini: t for t, ini in b.onde.items()}
        primeiro = np.array([d.fim[i] for i in b.onde.values()])
        ordem = np.argsort(primeiro)
        inis = np.array(list(b.onde.values()))[ordem]
        ini = inis[np.searchsorted(primeiro[ordem], d.fim[vivos])]
        tudo = dataclasses.replace(self.lote, trajectory=np.array([dona[i] for i in ini.tolist()], np.uint64),
                                   first_step=(vivos - ini).astype(np.uint32))
        b.db.report(tudo, surprise=sinal[0][vivos], uncertainty=sinal[1][vivos])

    def formula(self, vivos, sinal, idx, q):
        """A chance de cada janela sorteada, pela conta do experimento. Os recentes do banco são
        commits inteiros: descobre onde começam, e confere que são mesmo os últimos."""
        n, (c0, c1, c2) = len(vivos), MISTURA
        p = self.prioridade(vivos, sinal)
        pos = np.searchsorted(vivos, idx)
        sem = c0 * p[pos] + c2 / n
        novo = q - sem > 0.5 * c1 / (x.RECENTES * n)
        quantos = round(c1 / float(np.median((q - sem)[novo])))
        self.recentes.append(quantos)
        if pos[~novo].max() >= pos[novo].min() or not pos[~novo].max() < n - quantos <= pos[novo].min():
            raise SystemExit("DEFEITO: os recentes não são os últimos gravados")
        return sem + np.where(pos >= n - quantos, c1 / quantos, 0.0)


def rodar(semente, esc, jx):
    d = x.Dados(x.cenario("referencia"), semente)
    pasta = Path(tempfile.mkdtemp(prefix="jepa-banco-"))
    try:
        b = Banco(d, semente, pasta / "banco")
        with b.db:
            feitos = []
            def sorteio(*a):
                feitos.append(b.sorteio(*a))
                return feitos[-1]
            l = x.rodar(x.cenario("referencia"), semente, esc["lr"], esc["omega"], esc["beta"], BRACOS, jx, d, sorteio)
            v = b.db.verify()
    finally:
        shutil.rmtree(pasta)
    return {**l, "saude": b.saude, "s_gravar": round(b.s_gravar, 1), "verify": v["ok"],
            "chance_desvio": max(s.chance for s in feitos), "lotes_conferidos": sum(s.feitos for s in feitos),
            "recentes": feitos[1].recentes}


class SorteioPorRobo(x.Sorteio):
    """O sorteio do experimento, de arquivo, só com o teto por fonte de `SorteioNoBanco`."""

    def __init__(self, *args):
        super().__init__(*args)
        self.dd = copy.copy(self.dd)
        self.dd.traj = self.dd.traj % ROBOS


def operario():
    jx = x.preparar_jax()
    for linha in sys.stdin:
        cen, s, lr, o, b, _ = json.loads(linha)
        if cen["nome"] == "sem_banco":
            l = x.rodar(cen, s, lr, o, b, BRACOS, jx, None, SorteioPorRobo)
        else:
            l = rodar(s, {"lr": lr, "omega": o, "beta": b}, jx)
        print(json.dumps(l), flush=True)


def relatar(arquivo):
    ls = sorted(x.ler([arquivo], BRACOS), key=lambda l: l["semente"])
    antes = {l["semente"]: l for l in x.ler([Path(__file__).parent / "resultados/bruto.jsonl"]) if l["cenario"] == "referencia"}
    pct = lambda v: "{:+.2f} % ({:+.2f} a {:+.2f})".format(*(100 * i for i in v)).replace(".", ",")
    print(f"{len(ls)} sementes, {sum(l['lotes_conferidos'] for l in ls)} lotes de {x.LOTE} conferidos bit a bit, "
          f"verify {'certo em todas' if all(l['verify'] for l in ls) else 'COM DEFEITO'}.")
    print("Passos que o vigia não soltou:", sum(n for l in ls for s, n in l["saude"].items() if s != "healthy"), "de",
          sum(sum(l["saude"].values()) for l in ls))
    print(f"Maior diferença relativa entre a chance (ou o peso) anunciada e a fórmula: {max(l['chance_desvio'] for l in ls):.1e}")
    print(f"Gravar: {np.mean([l['s_gravar'] for l in ls]):.0f} s por semente.\n")
    print("| O quê | Arquivo | Banco | Diferença na mesma semente |")
    print("|---|---|---|---|")
    for b in BRACOS:
        e = [np.mean([x.principal(l, b) for l in g]) for g in ([antes[l["semente"]] for l in ls], ls)]
        dif = x.intervalo([x.principal(l, b) / x.principal(antes[l["semente"]], b) - 1 for l in ls])
        print(f"| Erro de {b} | {e[0]:.4f} | {e[1]:.4f} | {pct(dif)} |")
    for g, nome in (("tudo", "principal"), ("sem_ruido", "sem ruído"), ("contato", "nos contatos")):
        ganho = lambda l: 1 - x.principal(l, "C", g) / x.principal(l, "A", g)
        cols = [pct(x.intervalo([ganho(l) for l in grupo])) for grupo in ([antes[l["semente"]] for l in ls], ls)]
        print(f"| Ganho de C contra A, {nome} | {cols[0]} | {cols[1]} | |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("rodar")
    r.add_argument("--sementes", type=x.sementes, default=range(1, 21))
    r.add_argument("--saida", required=True)
    r.add_argument("--sem-banco", action="store_true", help="de arquivo, só com o teto por robô: separa o efeito dele")
    s.add_parser("relatar").add_argument("arquivo")
    s.add_parser("operario")
    a = p.parse_args()
    os.environ.setdefault("JEPADB_BIN", str(x.RAIZ / "target/release/jepadb"))
    if a.cmd == "rodar":
        esc = json.loads((Path(__file__).parent / "resultados/escolha.json").read_text())
        cen = {**x.cenario("referencia"), **({"nome": "sem_banco"} if a.sem_banco else {})}
        x.em_paralelo([(cen, s, esc["lr"], esc["omega"], esc["beta"], BRACOS) for s in a.sementes], a.saida, __file__)
    elif a.cmd == "relatar":
        relatar(a.arquivo)
    else:
        operario()


if __name__ == "__main__":
    main()
