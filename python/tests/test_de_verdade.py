"""O cliente contra o `jepadb serve` de verdade. Sem o binário compilado, se pula.

    cargo build -p jepa-server && python -m pytest python
"""

import os
import pickle
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import nova_epoca, passos
from test_cliente import confere

import jepadb

ALVO = Path(__file__).resolve().parents[2] / "target"
BINARIOS = sorted((p for p in ALVO.glob("*/jepadb") if p.is_file()), key=lambda p: p.stat().st_mtime)
if not BINARIOS:
    pytest.skip("sem o binário: cargo build -p jepa-server", allow_module_level=True)


@pytest.fixture(scope="module")
def pasta(tmp_path_factory):
    os.environ["JEPADB_BIN"] = str(BINARIOS[-1])
    return tmp_path_factory.mktemp("banco")


@pytest.fixture(scope="module")
def db(pasta):
    with jepadb.connect(pasta) as d:
        yield d


def mata(db):
    """`kill -9` no servidor. Ele pode voltar sozinho antes de a próxima linha rodar."""
    morto = db._server
    os.kill(morto.pid, signal.SIGKILL)
    morto.wait()


def juntos(n, f):
    """Roda `f(0)` a `f(n - 1)` ao mesmo tempo, e devolve os erros."""
    erros, largada = [], threading.Barrier(n)

    def um(i):
        largada.wait()
        try:
            f(i)
        except BaseException as e:
            erros.append(e)

    linhas = [threading.Thread(target=um, args=(i,), daemon=True) for i in range(n)]
    for t in linhas:
        t.start()
    for t in linhas:
        t.join(60)
    assert not any(t.is_alive() for t in linhas), "alguém ficou preso"
    return erros


def grava(db, ep, fonte, z, a):
    with db.record(ep, source=fonte, key="a", without_people=True) as t:
        for i in range(len(z)):
            t.append(z[i], action=a[i] if i else None, ts=1000 * i)
    assert t.confirmed == len(z)
    return t.trajectory


@pytest.fixture(scope="module")
def cheio(db):
    """Uma época com três trajetórias já avaliadas pelo vigia."""
    ep = nova_epoca(db)
    acervo = {}
    for k in range(3):
        z, a = passos(k, 200 * (k + 1))
        acervo[grava(db, ep, f"cam{k}", z, a)] = (z, a)
    db.settle()
    return ep, acervo


@pytest.mark.parametrize("dtype", ["f16", "f32", "bf16"])
def test_jepa_0009_r1_ida_e_volta(db, dtype):
    ep = nova_epoca(db, pesos=b"ida", dtype=dtype)
    z, a = passos(5, 40, dtype=np.float32)
    falta = np.array([False, True, False, False])
    with db.record(ep, source=f"ida-{dtype}") as t:  # sem declarar nada, vai cifrado
        for i in range(40):
            t.append(None if i == 4 else z[i], action=a[i] if i else None, proprio=a[i], ts=i,
                     absent=falta if i == 2 else None)
    lido = db.read(t.trajectory, ep)
    volta = jepadb.from_bf16(lido.patches) if dtype == "bf16" else lido.patches
    bons = [i for i in range(40) if i not in (2, 4)]
    erro = {"f16": 2**-10, "f32": 0, "bf16": 2**-8}[dtype]
    assert np.allclose(volta[bons], z[bons], rtol=erro, atol=1e-7)
    assert lido.absent[4].all() and np.array_equal(lido.absent[2], falta) and not lido.absent[bons].any()
    assert np.array_equal(lido.actions[1:], a[1:]) and np.isnan(lido.actions[0]).all()
    assert np.array_equal(lido.proprio, a[:40]) and np.all(lido.err_rel_max == 0)
    assert np.array_equal(db.read(t.trajectory, ep, 10, 13).index, [10, 11, 12])


def test_replay_de_ponta_a_ponta(db, cheio):
    ep, acervo = cheio
    uso = {"window": 4, "context": 2, "batch_size": 16, "seed": 7, "batches": 9}
    lotes = list(db.replay(ep, **uso))
    assert [b.index for b in lotes] == list(range(9))
    for b in lotes:
        confere(b, acervo)
        assert np.all(b.weight == 1) and np.allclose(b.probability, 1 / (197 + 397 + 597))
    parte = list(db.replay(ep, first=2, stride=3, lsn=int(lotes[0].meta["lsn"]), **uso))
    assert [b.index for b in parte] == [2, 5, 8]
    assert all(np.array_equal(b.patches, lotes[b.index].patches) for b in parte)
    resumo = next(db.replay(ep, patches=False, lsn=int(lotes[0].meta["lsn"]), **uso))
    assert resumo.patches is None
    assert np.allclose(resumo.summary, lotes[0].patches.astype(np.float32).mean(2), atol=2e-3)


def test_o_que_o_treino_mede_muda_o_sorteio(db, cheio):
    ep, _ = cheio
    uso = {"window": 4, "context": 2, "seed": 3, "policy": "jepadb"}
    who = db.bundle(ep, predictor=b"preditor", max_horizon=1)
    for lote in db.replay(ep, window=4, context=2, batch_size=256, batches=30):
        alvo = lote.trajectory[:, None] == lote.trajectory.min()
        db.report(lote, surprise=np.where(alvo, 5.0, 0.01) * np.ones((256, 2)), uncertainty=np.ones(256), bundle=who)
    lote = next(db.replay(ep, batch_size=2000, bundle=who, **uso))
    fatia = np.mean(lote.trajectory == lote.trajectory.min())
    assert fatia > 0.25 > 197 / 1191, fatia
    # O peso desfaz o viés: a fatia pesada volta a ser a do acervo.
    pesada = np.mean(lote.weight * (lote.trajectory == lote.trajectory.min()))
    assert pesada == pytest.approx(197 / 1191, abs=0.04)


def test_quem_perdeu_a_vez_sabe_na_hora(db, pasta):
    """Outro cliente assume a gravação. Quem espera o `flush` recebe o erro, e não fica preso."""
    ep = nova_epoca(db)
    z, _ = passos(1, 3)
    t = db.record(ep, source="revezada", key="a", without_people=True)
    t.append(z[0], ts=0)
    t.flush()
    with jepadb.connect(pasta) as outro:
        novo = outro.record(ep, source="revezada", key="a", without_people=True)
        t.append(z[1], ts=1)
        desde = time.monotonic()
        with pytest.raises(jepadb.JepaError, match="JEPA_E_FENCED"):
            t.flush()
        assert time.monotonic() - desde < 5
        for i in range(2):  # o que já está gravado vem igual, e é aceito
            novo.append(z[i], ts=i)
        novo.close()
        assert novo.confirmed == 2


def test_servidor_mudo_nao_prende_quem_grava(tmp_path, pasta, monkeypatch):
    """A rede some sem avisar, ou o servidor congela: o TCP segue aberto, e ninguém responde."""
    monkeypatch.setattr(jepadb.client, "ALIVE_S", 1)
    db = jepadb.connect(tmp_path / "b")
    ep = nova_epoca(db)
    z, _ = passos(1, 20)
    t = db.record(ep, source="cam", key="a", without_people=True, timeout=2)
    t.append(z[0], ts=0)
    assert t.flush() == 1
    os.kill(db._server.pid, signal.SIGSTOP)
    saiu = []

    def espera():
        t.append(z[1], ts=1)
        with pytest.raises(jepadb.JepaError, match="JEPA_E_UNREACHABLE"):
            t.flush()
        saiu.append(True)

    fio = threading.Thread(target=espera, daemon=True)
    fio.start()
    fio.join(25)
    os.kill(db._server.pid, signal.SIGCONT)
    assert saiu, "o cliente ficou preso"
    # O servidor volta a responder, e o passo que esperava é gravado.
    assert t.flush() == 2
    t.close()


def test_o_que_foi_confirmado_sobrevive_ao_kill_9(tmp_path, pasta):
    db = jepadb.connect(tmp_path / "b")
    ep = nova_epoca(db)
    z, a = passos(1, 900)
    t = db.record(ep, source="cam", key="a", without_people=True)
    for i in range(500):
        t.append(z[i], action=a[i] if i else None, ts=i)
        if i == 299:
            confirmados = t.flush()
    assert confirmados == 300
    mata(db)
    # Quem grava nem precisa saber: o servidor volta, e ele continua.
    for i in range(500, 900):
        t.append(z[i], action=a[i], ts=i)
    t.close()
    assert t.confirmed == 900
    assert np.array_equal(db.read(t.trajectory, ep).patches, z)
    assert db.verify()["ok"]
    # No meio do treino também.
    db.settle()
    uso = {"window": 4, "batch_size": 8, "batches": 6, "lsn": db.status()["lsn"]}
    certo = list(db.replay(ep, **uso))
    lotes = db.replay(ep, **uso)
    visto = [next(lotes)]
    mata(db)
    visto += lotes
    assert [b.index for b in visto] == list(range(6))
    assert all(np.array_equal(x.patches, y.patches) for x, y in zip(visto, certo))
    db.close()


def test_fechar_uma_trajetoria_curta_nao_espera_prazo(db, cheio):
    import time

    ep, acervo = cheio
    z, a = acervo[min(acervo)]
    demora = []
    for k in range(20):
        inicio = time.perf_counter()
        grava(db, ep, f"curta{k}", z[:5], a)
        demora.append(time.perf_counter() - inicio)
    # Um prazo de 200 ms aparece em todas. Um disco lento, só em algumas.
    assert sorted(demora)[5] < 0.15, demora


def test_busca_traz_o_que_veio_depois(db, cheio):
    ep, acervo = cheio
    t = max(acervo)
    z, a = acervo[t]
    # O índice guarda um passo a cada tantos.
    i = 4 * int(db.search(ep, z[0].mean(0)).meta["step_stride"])
    perto = z[i].astype(np.float32).mean(0)
    achados = db.search(ep, perto, k=3, horizon=5)
    assert len(achados) == 3 and achados.complete and achados.patches is None
    assert (achados.trajectory[0], achados.first_step[0]) == (t, i)
    assert np.all(np.diff(achados.distance) >= 0) and achados.distance[0] == pytest.approx(0, abs=1e-5)
    assert achados.steps[0] == 6 and achados.stop[0] == "horizon"
    assert np.array_equal(achados.actions[0], a[i:i + 6])
    assert np.array_equal(achados.ts[0], 1000 * np.arange(i, i + 6))
    outros = db.search(ep, perto, k=3, horizon=5, patches=True, except_trajectories=[t])
    assert t not in outros.trajectory
    onde = acervo[int(outros.trajectory[0])][0][int(outros.first_step[0]):][:outros.steps[0]]
    assert np.array_equal(outros.patches[0, :outros.steps[0]], onde)
    nenhum = db.search(ep, perto, except_trajectories=acervo)
    assert len(nenhum) == 0 and nenhum.summary.shape == (0, 17, 3)


def test_busca_antes_do_vigia_avisa(db):
    ep = nova_epoca(db, pesos=b"pesos de quem busca cedo")
    z = passos(9, 5)[0]
    with db.record(ep, source="camera de quem busca cedo") as t:
        for x in z:
            t.append(x)
    with pytest.warns(UserWarning, match="esperam o vigia"):
        assert len(db.search(ep, z[0].mean(0))) == 0


def test_os_erros_chegam_com_o_codigo(db, cheio):
    ep, acervo = cheio
    primeira = min(acervo)
    z, a = acervo[primeira]

    def codigo(f):
        with pytest.raises(jepadb.JepaError) as e:
            f()
        return e.value.code

    assert grava(db, ep, "cam0", z, a) == primeira  # os mesmos passos de novo: aceito
    assert codigo(lambda: grava(db, ep, "cam0", z + 1, a)) == "JEPA_E_CONFLICT"
    assert codigo(lambda: db.read(999, ep)) == "JEPA_E_NOT_FOUND"
    assert codigo(lambda: db.replay(ep, window=2, batch_size=0).__next__()) == "JEPA_E_INVALID"
    velho = db.record(ep, source="dois", key="a")
    db.record(ep, source="dois", key="a")
    velho.append(z[0])
    assert codigo(velho.flush) == "JEPA_E_FENCED"
    nova = db.epoch(b"sem aprovar", license="MIT", grid=(2, 2), dim=3, dtype="f16")
    assert codigo(lambda: grava(db, nova, "tres", z, a)) in ("JEPA_E_INVALID", "JEPA_E_SPACE_MISMATCH")
    db.approve(nova, person="teste", why="para testar")
    grava(db, nova, "tres", z, a)
    with pytest.raises(jepadb.JepaError, match="referência"):
        db.epoch(b"colapsado", license="MIT", grid=(2, 2), dim=3, dtype="f16", reference=np.ones((256, 4, 3)))


def test_torch_com_processos(db, cheio):
    torch = pytest.importorskip("torch")
    from jepadb.torch import Replay

    ep, acervo = cheio
    dados = Replay(db, ep, window=4, context=2, batch_size=16, batches=10, seed=5)
    um, tres = list(dados.loader()), list(dados.loader(num_workers=3))
    assert [b.index for b in tres] == list(range(10))
    for x, y in zip(um, tres, strict=True):
        assert torch.equal(x.patches, y.patches) and torch.equal(x.actions, y.actions)
        assert x.meta["run"] == y.meta["run"]


def test_o_exemplo_roda_inteiro():
    """Pequeno demais para o preditor aprender: aqui só se cobra o caminho todo."""
    pytest.importorskip("torch")
    import subprocess
    import sys

    exemplo = Path(__file__).resolve().parents[1] / "examples/video_to_training.py"
    poucos = ["--trajetorias", "15", "--passos-encoder", "60", "--lotes", "6", "--processos", "1"]
    r = subprocess.run([sys.executable, str(exemplo), *poucos], capture_output=True, text=True, timeout=120)
    for dito in ("kill -9", "igual bit a bit", "sorteio por prioridade", "Nas transições com toque"):
        assert dito in r.stdout, r.stdout + r.stderr


def test_apagada_nao_volta_por_lugar_nenhum(db):
    ep = nova_epoca(db, pesos=b"pesos de quem apaga")
    for k in ("fica", "sai"):
        with db.record(ep, source="camera do apagar", key=k) as t:
            for z in passos(9, 40)[0]:
                t.append(z)
    r = db.erase(source="camera do apagar", key="sai", person="teste")
    assert r["erased"] == [t.trajectory] and not r["clear_bytes_left"]
    with pytest.raises(jepadb.JepaError, match="JEPA_E_SHREDDED"):
        db.read(t.trajectory, ep)
    assert db.erase(t.trajectory, person="teste")["erased"] == [t.trajectory]  # repetir é seguro


def test_a_fonte_que_faz_pausa_nao_segura_os_ultimos_passos(db):
    ep = nova_epoca(db, pesos=b"pesos de quem faz pausa")
    z = passos(9, 5)[0]
    esperando = lambda: db.status()["steps_by_health"].get("unknown", 0)
    antes = esperando()
    with db.record(ep, source="camera da pausa") as t:
        for volta in (1, 2):  # a segunda pausa também conta
            for x in z:
                t.append(x)
            fim = time.monotonic() + 5
            while (chegou := esperando() - antes) < 5 * volta and time.monotonic() < fim:
                time.sleep(0.02)
            assert chegou == 5 * volta  # sem `flush`
    assert np.array_equal(db.read(t.trajectory, ep).index, np.arange(10))


def test_treinar_ao_vivo_sem_esperar_o_vigia(db):
    """A fonte nem parou de gravar, e o treino já usa o que chegou. O que o vigia reprova sai."""
    ep = nova_epoca(db, pesos=b"ao vivo")
    z, a = passos(11, 60)
    with db.record(ep, source="ao vivo", key="a") as t:
        for i in range(40):
            t.append(z[i], action=a[i] if i else None, ts=i)
        t.flush()
        pedido = {"window": 4, "batch_size": 64, "batches": 2, "seed": 3}
        with pytest.raises(jepadb.JepaError, match="include_unjudged"):
            next(db.replay(ep, **pedido))
        lotes = list(db.replay(ep, **pedido, include_unjudged=True))
        assert lotes[0].meta["windows"] == "37"
        for b in lotes:
            for k, de in enumerate(b.first_step):
                assert np.array_equal(b.patches[k], z[de:de + 4])
        for i in range(40, 60):
            t.append(z[i], action=a[i], ts=i)
        t.flush()
        assert next(db.replay(ep, **pedido, include_unjudged=True)).meta["windows"] == "57"

        # No meio do treino, o trecho de 10 a 49 é reprovado. O treino segue, sem ele.
        treino = db.replay(ep, **{**pedido, "batches": 200}, include_unjudged=True)
        next(treino)
        db._act("set_health", {"epoch": ep.id, "trajectory": t.trajectory, "from": 10, "to": 50,
                               "health": "quarantined", "person": "teste", "why": "vetor ruim"})
        *_, ultimo = treino
        assert set(ultimo.first_step) <= {*range(7), *range(50, 57)}
        assert next(db.replay(ep, **pedido, include_unjudged=True)).meta["windows"] == "14"


def test_varias_gravacoes_na_mesma_conexao_passam_por_uma_queda(tmp_path, pasta):
    """Gravar em paralelo, por uma conexão só, é o que o README recomenda para importar."""
    z, _ = passos(21, 400)
    with jepadb.connect(tmp_path / "b") as db:
        ep = nova_epoca(db)
        meio = threading.Barrier(8, action=lambda: mata(db))

        def uma(i):
            with db.record(ep, source=f"cam{i}", key="a") as t:
                for x in z[:200]:
                    t.append(x)
                t.flush()
                meio.wait(30)
                for x in z[200:]:
                    t.append(x)
            assert np.array_equal(db.read(t.trajectory, ep).patches, z)

        assert not juntos(8, uma)
        assert db.status()["steps"] == 8 * 400
        assert db._server.poll() is None
    # Quem subiu o servidor é quem o para: nenhum sobra, nem um segundo que tenha subido junto.
    with pytest.raises(FileNotFoundError):
        (tmp_path / "b" / "endpoint").read_text()


def test_varios_programas_abrem_o_banco_ao_mesmo_tempo(tmp_path, pasta):
    abertos = []
    erros = juntos(4, lambda i: abertos.append(jepadb.connect(tmp_path / "b")))
    try:
        assert not erros
        assert [d.status()["steps"] for d in abertos] == [0] * 4
        assert sum(d._server is not None for d in abertos) == 1
    finally:
        for d in abertos:
            d.close()


def test_a_porta_do_banco_caido_e_de_outro_banco(tmp_path, pasta):
    """Depois de uma queda de energia, `endpoint` fica na pasta, e a porta pode ter outro dono."""
    with jepadb.connect(tmp_path / "um") as um, jepadb.connect(tmp_path / "dois") as dois:
        nova_epoca(dois)
        mata(dois)
        dois.close()
        (tmp_path / "dois" / "endpoint").write_text(um.endpoint)
        with jepadb.connect(tmp_path / "dois") as volta:
            assert len(volta.epochs()) == 1 and volta.endpoint != um.endpoint
        assert not um.epochs()


def test_o_servidor_volta_com_quem_o_subiu_parado(tmp_path, pasta):
    """Com o `DataLoader`, quem subiu o servidor só espera: quem nota a queda é outro processo."""
    z, _ = passos(22, 40)
    with jepadb.connect(tmp_path / "b") as dono, pickle.loads(pickle.dumps(dono)) as outro:
        ep = nova_epoca(dono)
        mata(dono)
        with outro.record(ep, source="cam", timeout=20) as t:
            for x in z:
                t.append(x)
        assert t.confirmed == 40


def test_a_epoca_lida_do_banco_serve_para_os_dois_papeis(db):
    ep = db.epoch(b"contexto", target=b"alvo", ema=True, license="MIT", grid=(2, 2), dim=3, dtype="f16")
    db.approve(ep, person="teste", why="teste")
    lida = next(e for e in db.epochs() if e.id == ep.id)
    assert lida == ep
    with db.record(lida, source="alvo", role="target") as t:
        for x in passos(23, 5)[0]:
            t.append(x)
    assert t.confirmed == 5
