"""Um uso qualquer, sorteado, contra o servidor de verdade e contra um modelo na memória.

O modelo é um dicionário com o que devia estar lá. A cada rodada se grava, interrompe,
continua, reenvia, apaga e mata o servidor, em ordem sorteada; depois, leitura, lote de
treino, busca, situação e conferência têm de dizer o mesmo que ele.

    JEPA_MODELO=50 python -m pytest python/tests/test_modelo.py     # 50 rodadas, outra semente a cada uma
"""

import os
import signal
from dataclasses import dataclass, field

import jepadb
import numpy as np
import pytest
from test_de_verdade import BINARIOS

RODADAS = int(os.environ.get("JEPA_MODELO", "2"))
DIM, PATCHES, JANELA = 6, 4, 5
TIPOS = {"f16": np.float16, "f32": np.float32, "bf16": np.float32}


@dataclass
class Trilha:
    fonte: str
    chave: str
    epoca: object
    numero: int = None
    z: list = field(default_factory=list)
    a: list = field(default_factory=list)
    ts: list = field(default_factory=list)
    fechada: bool = False


class Uso:
    def __init__(self, db, semente):
        self.db, self.r = db, np.random.default_rng(semente)
        self.epocas = [db.epoch(f"pesos {d}".encode(), license="MIT", grid=(2, 2), dim=DIM, dtype=d) for d in TIPOS]
        for e in self.epocas:
            db.approve(e, person="teste", why="modelo")
        self.vivas, self.apagadas, self.feito = {}, set(), []

    def passo(self, t):
        z = self.r.normal(size=(PATCHES, DIM)).astype(TIPOS[t.epoca.dtype])
        if t.epoca.dtype == "bf16":
            z = jepadb.from_bf16(jepadb.to_bf16(z))  # só o que cabe em BF16, para comparar bit a bit
        return z, self.r.normal(size=2).astype(np.float32), len(t.z) * 1000

    def abrir(self, t, **mais):
        return self.db.record(t.epoca, t.fonte, key=t.chave, without_people=t.fonte == "fonte 0", **mais)

    def grava(self, t, n, *, cai=False, **mais):
        """Mais `n` passos. Com `cai`, o servidor morre no meio; sem fechar, a trilha segue aberta."""
        fecha = self.r.random() < 0.5
        try:
            with self.abrir(t, resume=bool(t.z), **mais) as g:
                assert g.next_step == len(t.z)
                t.numero = g.trajectory
                morre = self.r.integers(n) if cai else -1
                for i in range(n):
                    z, a, ts = self.passo(t)
                    g.append(z, action=a if t.z else None, ts=ts)
                    t.z.append(z), t.a.append(a if len(t.z) > 1 else None), t.ts.append(ts)
                    if i == morre:
                        self.mata()
                if not fecha:
                    raise InterruptedError
        except InterruptedError:
            pass
        t.fechada = fecha
        self.vivas[t.numero] = t

    def mata(self):
        os.kill(self.db._server.pid, signal.SIGKILL)
        self.feito.append("kill -9")

    # ------------------------------------------------------------ o que se faz

    def nova(self, **mais):
        t = Trilha(f"fonte {self.r.integers(3)}", f"chave {len(self.feito)} {self.r.integers(1 << 30)}",
                   self.epocas[self.r.integers(3)])
        # Com menos passos que a dimensão, e mais nenhum na fonte, o vigia não decide.
        self.grava(t, int(self.r.integers(DIM, 120)), **mais)
        self.feito.append(f"nova {t.numero}: {len(t.z)} passos, fechada={t.fechada}")

    def nova_com_queda(self):
        self.nova(cai=True)

    def uma(self, aberta=None):
        quais = [t for t in self.vivas.values() if aberta is None or t.fechada != aberta]
        return quais[self.r.integers(len(quais))] if quais else None

    def continua(self):
        if t := self.uma(aberta=True):
            self.feito.append(f"continua {t.numero} do {len(t.z)}")
            self.grava(t, int(self.r.integers(1, 60)), cai=self.r.random() < 0.3)

    def reenvia(self):
        """O mesmo começo, outra vez, é aceito, e não muda nada. Um passo diferente é recusado."""
        if t := self.uma(aberta=True):
            self.feito.append(f"reenvia {t.numero}")
            n = int(self.r.integers(1, len(t.z) + 1))
            g = self.abrir(t)
            for i in range(n):
                g.append(t.z[i], action=t.a[i], ts=t.ts[i])
            assert g.flush() == max(n, g.confirmed)
            g = self.abrir(t)
            for i in range(n):
                g.append(t.z[i] + (i == n - 1), action=t.a[i], ts=t.ts[i])
            with pytest.raises(jepadb.JepaError) as e:
                g.flush()
            assert e.value.code == "JEPA_E_CONFLICT", e.value

    def grava_na_fechada(self):
        if t := self.uma(aberta=False):
            self.feito.append(f"grava na fechada {t.numero}")
            with pytest.raises(jepadb.JepaError) as e:
                g = self.abrir(t, resume=True)
                z, a, ts = self.passo(t)
                g.append(z, action=a, ts=ts)
                g.flush()
            assert e.value.code == "JEPA_E_INVALID", e.value

    def apaga(self):
        if t := self.uma():
            self.feito.append(f"apaga {t.numero}")
            r = self.db.erase(t.numero, person="teste") if self.r.random() < 0.5 else \
                self.db.erase(source=t.fonte, key=t.chave, person="teste")
            assert r["erased"] == [t.numero]
            del self.vivas[t.numero]
            self.apagadas.add(t.numero)
            if self.r.random() < 0.3:  # o nome ficou livre, e o que vier é outra trajetória
                self.grava(nova := Trilha(t.fonte, t.chave, t.epoca), int(self.r.integers(DIM, 40)))
                assert nova.numero != t.numero

    def le(self):
        if t := self.uma():
            de = int(self.r.integers(len(t.z)))
            ate = int(self.r.integers(de + 1, len(t.z) + 20))
            self.feito.append(f"lê {t.numero}, de {de} a {ate}")
            if ate <= len(t.z):
                return self.confere_trecho(t, self.db.read(t.numero, t.epoca, de, ate), de, ate)
            with pytest.raises(jepadb.JepaError) as e:  # passar do fim é erro, e não um trecho mais curto
                self.db.read(t.numero, t.epoca, de, ate)
            assert e.value.code == "JEPA_E_NOT_FOUND", e.value

    def confere_trecho(self, t, s, de, ate):
        assert list(s.index) == list(range(de, ate))
        assert np.array_equal(self.numeros(t, s.patches), np.stack(t.z[de:ate]))
        assert list(s.ts) == t.ts[de:ate]
        for k, a in enumerate(t.a[de:ate]):
            assert s.actions is None or np.array_equal(s.actions[k], a) if a is not None else True
        assert s.actions is not None or ate - de == 1 and de == 0

    @staticmethod
    def numeros(t, x):
        return jepadb.from_bf16(x) if t.epoca.dtype == "bf16" else x

    # ---------------------------------------------------- o que tem de bater

    def confere(self):
        db = self.db
        db.settle()
        s = db.status()
        assert s["steps"] == sum(len(t.z) for t in self.vivas.values())
        assert db.verify()["ok"]
        for t in self.vivas.values():
            self.confere_trecho(t, db.read(t.numero, t.epoca), 0, len(t.z))
        for n in self.apagadas:
            with pytest.raises(jepadb.JepaError) as e:
                db.read(n, self.epocas[0])
            assert e.value.code in ("JEPA_E_SHREDDED", "JEPA_E_NOT_FOUND"), e.value
        for ep in self.epocas:
            minhas = {n: t for n, t in self.vivas.items() if t.epoca is ep}
            janelas = sum(max(0, len(t.z) - JANELA + 1) for t in minhas.values())
            if janelas:
                self.confere_lotes(ep, minhas, janelas)
            if minhas:
                self.confere_busca(ep, minhas)

    def confere_lotes(self, ep, minhas, janelas):
        pedido = {"window": JANELA, "context": 2, "batch_size": 16, "batches": 4, "seed": int(self.r.integers(1 << 30))}
        lotes = list(self.db.replay(ep, **pedido))
        for b in lotes:
            assert int(b.meta["windows"]) == janelas
            for k, (n, de) in enumerate(zip(b.trajectory, b.first_step)):
                t = minhas[int(n)]
                assert np.array_equal(self.numeros(t, b.patches[k]), np.stack(t.z[de:de + JANELA]))
                assert all(np.array_equal(b.actions[k, i], t.a[de + i]) for i in range(JANELA) if de + i)
        outra_vez = self.db.replay(ep, **pedido, lsn=int(lotes[0].meta["lsn"]))
        assert all(np.array_equal(x.patches, y.patches) for x, y in zip(lotes, outra_vez, strict=True))
        self.db.report(lotes[0], surprise=self.r.random(16))

    def confere_busca(self, ep, minhas):
        q = self.r.normal(size=DIM)
        h = self.db.search(ep, q, k=4, horizon=3, min_gap=0)
        salto = int(h.meta["step_stride"])
        todos = []
        for n, t in minhas.items():
            for i in range(0, len(t.z), salto):
                v = t.z[i].astype(np.float64).mean(0)
                todos.append((1 - v @ q / np.linalg.norm(v) / np.linalg.norm(q), n, i))
        todos.sort()
        assert len(h) == min(4, len(todos))
        assert h.distance == pytest.approx([d for d, _, _ in todos[:4]], abs=2e-3)
        for k, (n, de) in enumerate(zip(h.trajectory, h.first_step)):
            t = minhas[int(n)]
            assert h.steps[k] == min(4, len(t.z) - de)
            assert all(np.array_equal(h.actions[k, i], t.a[de + i]) for i in range(1, h.steps[k]))


@pytest.mark.parametrize("semente", range(1 if RODADAS <= 2 else max(1, RODADAS // 5)))
def test_uso_sorteado_bate_com_o_modelo(tmp_path, monkeypatch, semente):
    monkeypatch.setenv("JEPADB_BIN", str(BINARIOS[-1]))
    with jepadb.connect(tmp_path / "b") as db:
        uso = Uso(db, semente)
        acoes = [uso.nova, uso.nova, uso.nova_com_queda, uso.continua, uso.continua, uso.reenvia, uso.grava_na_fechada,
                 uso.apaga, uso.le, uso.le, uso.mata]
        try:
            for _ in range(RODADAS if RODADAS <= 2 else 5):
                for _ in range(25):
                    acoes[uso.r.integers(len(acoes))]()
                uso.confere()
        except BaseException:
            print("\n".join(uso.feito[-40:]))
            raise
