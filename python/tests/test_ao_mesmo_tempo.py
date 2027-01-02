"""Muitos clientes ao mesmo tempo, com o servidor morto no meio.

Gravam, treinam, leem, buscam e apagam juntos, cada um na sua conexão. O conteúdo de cada
passo sai do nome da trajetória, então qualquer um confere o que recebe sem combinar nada.

    JEPA_JUNTOS=60 python -m pytest python/tests/test_ao_mesmo_tempo.py     # 60 segundos
"""

import os
import signal
import threading
import time
import warnings

import jepadb
import numpy as np
from test_de_verdade import BINARIOS

SEGUNDOS = float(os.environ.get("JEPA_JUNTOS", "8"))
GRADE, DIM, PASSOS = (2, 2), 8, 300


def filme(k):
    r = np.random.default_rng(k)
    return r.normal(size=(PASSOS, 4, DIM)).astype(np.float32), r.normal(size=(PASSOS, 2)).astype(np.float32)


class Juntos:
    def __init__(self, pasta):
        self.pasta, self.fim, self.erros = pasta, time.monotonic() + SEGUNDOS, []
        self.nome, self.prontas, self.pedidas, self.apagadas = {}, [], set(), set()  # número da trajetória -> de que filme ela é
        self.incompletas = 0
        self.conta = dict.fromkeys(("gravadas", "lotes", "buscas", "leituras", "apagadas", "quedas"), 0)
        self.trava = threading.Lock()

    def soma(self, o_que, n=1):
        with self.trava:
            self.conta[o_que] += n

    def em_volta(self, tarefa, semente):
        """Repete a tarefa até o fim. Quem lê aceita o servidor fora do ar, que volta; quem
        grava não pode nem perceber."""
        r = np.random.default_rng(semente)
        try:
            with jepadb.connect(self.pasta) as db:
                ep = db.epochs()[0]
                while time.monotonic() < self.fim and not self.erros:
                    try:
                        tarefa(db, ep, r)
                    except jepadb.JepaError as e:
                        if e.code != "JEPA_E_UNREACHABLE" or tarefa == self.grava:
                            raise
                        time.sleep(0.05)
        except BaseException as e:
            self.erros.append(e)
            raise

    def grava(self, db, ep, r):
        k = int(r.integers(1 << 40))
        z, a = filme(k)
        n = int(r.integers(DIM, PASSOS))
        with db.record(ep, source=f"robô {k % 5}", key=f"{k}", without_people=k % 5 == 0) as t:
            self.nome[t.trajectory] = k, n
            for i in range(n):
                t.append(z[i], action=a[i] if i else None, ts=i)
        assert t.confirmed == n
        self.prontas.append(t.trajectory)
        self.soma("gravadas")

    def treina(self, db, ep, r):
        ja_foram = set(self.apagadas)
        try:
            for b in db.replay(ep, window=4, batch_size=32, batches=5, seed=int(r.integers(1 << 30))):
                for k, (n, de) in enumerate(zip(b.trajectory, b.first_step)):
                    assert int(n) not in ja_foram, f"a trajetória {n} já tinha sido apagada"
                    z, a = filme(self.nome[int(n)][0])
                    assert np.array_equal(b.patches[k], z[de:de + 4]), (n, de)
                    assert np.array_equal(b.actions[k][1:], a[de + 1:de + 4]), (n, de)
                self.soma("lotes")
        except jepadb.TableChanged:
            # O servidor caiu, e a tabela refeita já não tem o que se apagou. Sem exclusão, seria defeito.
            # O pedido pode ser de antes deste treino, ainda sem resposta quando ele começou.
            assert self.pedidas - ja_foram
        except jepadb.JepaError as e:
            if e.code not in ("JEPA_E_NOT_FOUND", "JEPA_E_INVALID"):  # ainda não há janela avaliada
                raise
            assert not self.conta["lotes"], e
            time.sleep(0.2)

    def busca(self, db, ep, r):
        ja_foram = set(self.apagadas)
        q = r.normal(size=DIM)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # apagada entre o retrato e a leitura: faltar é o certo
            h = db.search(ep, q, k=5, horizon=3)
        self.incompletas += not h.complete
        for k, (n, de) in enumerate(zip(h.trajectory, h.first_step)):
            assert int(n) not in ja_foram, f"a trajetória {n} já tinha sido apagada"
            v = filme(self.nome[int(n)][0])[0][de].astype(np.float64).mean(0)
            certo = 1 - v @ q / np.linalg.norm(v) / np.linalg.norm(q)
            assert abs(certo - h.distance[k]) < 1e-4
        self.soma("buscas")

    def le(self, db, ep, r):
        if not self.prontas:
            return time.sleep(0.05)
        n = self.prontas[r.integers(len(self.prontas))]
        k, total = self.nome[n]
        ja_foi, de = n in self.apagadas, int(r.integers(total))
        try:
            s = db.read(n, ep, de, total)
        except jepadb.JepaError as e:
            if e.code != "JEPA_E_SHREDDED":
                raise
            return
        assert not ja_foi, f"a trajetória {n} já tinha sido apagada"
        assert np.array_equal(s.patches, filme(k)[0][de:total])
        self.soma("leituras")

    def apaga(self, db, ep, r):
        time.sleep(0.3)
        vivas = [n for n in self.prontas if n not in self.pedidas]
        if len(vivas) > 3:
            n = next(iter(self.pedidas - self.apagadas), None) or vivas[r.integers(len(vivas))]
            self.pedidas.add(n)
            db.erase(n, person="teste")
            self.apagadas.add(n)
            self.soma("apagadas")


def test_muitos_ao_mesmo_tempo_com_kill_9(tmp_path, monkeypatch):
    monkeypatch.setenv("JEPADB_BIN", str(BINARIOS[-1]))
    with jepadb.connect(tmp_path / "b") as dono:
        ep = dono.epoch(b"pesos", license="MIT", grid=GRADE, dim=DIM, dtype="f32")
        dono.approve(ep, person="teste", why="todos juntos")
        j = Juntos(tmp_path / "b")
        tarefas = [j.grava] * 4 + [j.treina] * 2 + [j.busca, j.le, j.le, j.apaga]
        linhas = [threading.Thread(target=j.em_volta, args=(t, i), daemon=True) for i, t in enumerate(tarefas)]
        for t in linhas:
            t.start()
        r = np.random.default_rng(99)
        while time.monotonic() < j.fim - 2 and not j.erros:
            time.sleep(r.uniform(1, 3))
            os.kill(dono._server.pid, signal.SIGKILL)
            dono.status()  # quem subiu o servidor o traz de volta
            j.soma("quedas")
        for t in linhas:
            t.join(60)
        assert not j.erros, j.erros
        assert not any(t.is_alive() for t in linhas), "alguém ficou preso"
        print(j.conta, "buscas incompletas:", j.incompletas)
        assert all(j.conta.values()), j.conta
        vivas = [n for n in j.prontas if n not in j.apagadas]
        assert dono.status()["steps"] == sum(j.nome[n][1] for n in vivas)
        for n in vivas:
            assert np.array_equal(dono.read(n, ep).patches, filme(j.nome[n][0])[0][:j.nome[n][1]])
        assert dono.verify()["ok"]
        assert dono.search(ep, np.ones(DIM)).complete, "a busca ainda acusa falta, e o verify diz que está tudo certo"
