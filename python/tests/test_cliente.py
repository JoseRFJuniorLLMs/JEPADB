import socket
import threading
import time

import numpy as np
import pytest
from conftest import nova_epoca, passos
from falso import TOKEN

import jepadb


def confere(lote, acervo):
    """Cada janela do lote tem os passos certos, com as ações certas."""
    for n in range(len(lote)):
        z, a = acervo[int(lote.trajectory[n])]
        i = lote.steps[n]
        assert np.array_equal(lote.patches[n], z[i])
        certo = a[i].copy()
        certo[i == 0] = 0
        assert np.array_equal(lote.actions[n], certo) and np.array_equal(lote.has_action[n], i > 0)
        assert np.array_equal(lote.ts[n], 1000 * i.astype(np.int64))


@pytest.mark.parametrize("dtype", ["f16", "f32", "bf16"])
def test_ida_e_volta_nos_tres_tipos(db, dtype):
    ep = nova_epoca(db, dtype=dtype)
    z, a = passos(1, 9, dtype=np.float32)
    falta = np.array([False, True, False, False])
    with db.record(ep, source="cam") as t:
        for i in range(9):
            t.append(None if i == 4 else z[i], action=a[i] if i else None, ts=i, absent=falta if i == 2 else None)
        assert t.flush() == 9
    lido = db.read(t.trajectory, ep, 1, 8)
    assert len(lido) == 7 and lido.index[0] == 1 and lido.meta["lsn"]
    volta = jepadb.from_bf16(lido.patches) if dtype == "bf16" else lido.patches
    erro = {"f16": 2**-10, "f32": 0, "bf16": 2**-8}[dtype]
    bons = [0, 1, 2, 4, 5, 6]
    assert np.allclose(volta[bons], z[1:8][bons], rtol=erro, atol=0)
    assert np.array_equal(lido.actions, a[1:8])


def test_bf16_arredonda_para_o_mais_proximo():
    x = np.array([0, -0.0, 1, 1 + 2**-8, 1 + 3 * 2**-8, 3.1415927, 1e-40, np.inf, -np.inf, 65504], np.float32)
    volta = jepadb.from_bf16(jepadb.to_bf16(x))
    assert volta[3] == 1 and volta[4] == 1 + 2**-6  # empate vai para o par
    assert np.allclose(volta[:7], x[:7], rtol=2**-8, atol=1e-40)
    assert np.isinf(volta[7]) and volta[8] == -np.inf
    assert np.isnan(jepadb.from_bf16(jepadb.to_bf16(np.array([np.nan], np.float32))))[0]


def test_jepa_0009_r2_o_with_so_termina_com_tudo_confirmado(db, servidor, epoca):
    z, _ = passos(1, 700)
    with db.record(epoca, source="cam") as t:
        for x in z:
            t.append(x)
        assert t.next_step == 700 and t.confirmed < 700
    assert t.confirmed == 700
    assert len(servidor.a.passos[t.trajectory, epoca.id, "shared"]) == 700


def test_jepa_0009_r3_gravar_de_novo(db, servidor, epoca):
    z, _ = passos(1, 20)

    def grava(z, **k):
        with db.record(epoca, source="cam", key="a", **k) as t:
            for i, x in enumerate(z):
                t.append(x, ts=i)
        return t

    primeira = grava(z)
    lsn = servidor.a.lsn
    assert grava(z).trajectory == primeira.trajectory and servidor.a.lsn == lsn
    with pytest.raises(jepadb.JepaError) as e:
        grava(z + 1)
    assert e.value.code == "JEPA_E_CONFLICT"
    # Continuar de onde parou, com outro escritor no lugar do antigo.
    velho = db.record(epoca, source="cam", key="a", resume=True)
    with db.record(epoca, source="cam", key="a", resume=True) as t:
        assert t.append(z[0], ts=20) == 20
    velho.append(z[1], ts=20)
    with pytest.raises(jepadb.JepaError) as e:
        velho.flush()
    assert e.value.code == "JEPA_E_FENCED"


def test_jepa_0009_r4_fila_cheia_espera_e_reenvia(db, servidor, epoca):
    servidor.cheio = 5
    z, _ = passos(1, 300)
    with db.record(epoca, source="cam") as t:
        for i, x in enumerate(z):
            t.append(x, ts=i)
    assert t.confirmed == 300 and t.waited >= 5 * 0.02
    assert np.array_equal(db.read(t.trajectory, epoca).patches, z)


def test_fila_sempre_cheia_desiste_com_erro_e_nao_calada(db, servidor, epoca):
    servidor.cheio = 10**9
    t = db.record(epoca, source="cam", timeout=0.2)
    t.append(passos(1, 1)[0][0])
    with pytest.raises(jepadb.Busy):
        t.flush()
    # Nada se perdeu: quando o banco desafoga, o mesmo passo entra.
    servidor.cheio = 0
    assert t.flush() == 1
    t.close()


@pytest.mark.parametrize("falha", ["cair_depois", "calar_depois"])
def test_conexao_cai_no_meio_da_gravacao(db, servidor, epoca, falha):
    setattr(servidor, falha, 2)
    z, _ = passos(1, 1000)
    with db.record(epoca, source="cam") as t:
        for i, x in enumerate(z):
            t.append(x, ts=i)
    assert t.waited > 0 and getattr(servidor, falha) is None
    assert np.array_equal(db.read(t.trajectory, epoca).patches, z)


def test_erro_de_quem_grava_nao_perde_o_que_ja_foi_visto(db, servidor, epoca):
    with pytest.raises(ZeroDivisionError):
        with db.record(epoca, source="cam") as t:
            t.append(passos(1, 1)[0][0])
            1 / 0
    assert t.confirmed == 1 and servidor.a.trajetorias[0]["aberta"]


def test_passo_de_forma_errada_e_recusado_antes_de_sair(db, epoca):
    with db.record(epoca, source="cam") as t:
        with pytest.raises(ValueError, match="4 vetores de 3"):
            t.append(np.zeros((4, 4), np.float16))
        with pytest.raises(TypeError, match="int64"):
            t.append(np.zeros((4, 3), np.int64))
    assert t.confirmed == 0


def test_a_memoria_de_quem_grava_pode_ser_reusada(db, epoca):
    quadro = np.zeros((4, 3), np.float16)
    with db.record(epoca, source="cam") as t:
        for i in range(5):
            quadro[:] = i
            t.append(quadro)
    assert np.array_equal(db.read(t.trajectory, epoca).patches[:, 0, 0], range(5))


@pytest.mark.parametrize("linhas", [1 << 30, 3])
def test_jepa_0009_r6_lotes_completos_e_repetiveis(db, servidor, epoca, acervo, linhas):
    servidor.linhas = linhas  # com 3, cada lote chega partido em várias mensagens
    uso = {"window": 4, "context": 2, "batch_size": 8, "batches": 6}
    lotes = list(db.replay(epoca, seed=7, **uso))
    assert [b.index for b in lotes] == list(range(6))
    for b in lotes:
        assert b.patches.shape == (8, 4, 4, 3) and b.actions.shape == (8, 4, 2) and b.context == 2
        confere(b, acervo)
    # A mesma semente dá o mesmo, também pedindo só uma parte dos números, e depois
    # de gravar mais, se o LSN for o mesmo.
    with db.record(epoca, source="nova") as t:
        for x in passos(9, 9)[0]:
            t.append(x)
    parte = list(db.replay(epoca, seed=7, first=1, stride=2, lsn=int(lotes[0].meta["lsn"]), **uso))
    assert [b.index for b in parte] == [1, 3, 5]
    for b in parte:
        assert np.array_equal(b.patches, lotes[b.index].patches)
    outra = next(db.replay(epoca, seed=8, **uso))
    assert not np.array_equal(outra.patches, lotes[0].patches)


def test_so_o_resumo(db, epoca, acervo):
    b = next(db.replay(epoca, window=2, batch_size=4, patches=False))
    assert b.patches is None and b.summary.shape == (4, 2, 3)


def test_medidas_valem_no_proximo_lsn(db, epoca, acervo):
    uso = {"window": 4, "context": 2, "seed": 1, "policy": "jepadb"}
    lote = next(db.replay(epoca, batch_size=8, **uso))
    assert np.all(lote.weight == 1)
    surpresa = np.full((8, 2), 0.1)
    surpresa[0] = 9
    db.report(lote, surprise=surpresa, uncertainty=np.ones(8))
    depois = next(db.replay(epoca, batch_size=64, **uso))
    assert depois.weight.min() < 0.5 < 1 < depois.weight.max()
    confere(depois, acervo)
    # No LSN de antes, a medida não existe.
    antes = next(db.replay(epoca, batch_size=8, lsn=int(lote.meta["lsn"]), **uso))
    assert np.array_equal(antes.patches, lote.patches) and np.all(antes.weight == 1)


def test_passo_repetido_no_lote_fica_com_a_media(db, servidor, epoca, acervo):
    lote = next(db.replay(epoca, window=4, context=2, batch_size=64))
    v = np.random.default_rng(0).random((64, 2))
    v[3] = np.nan
    db.report(lote, surprise=v)
    certo = {}
    for t, i, x in zip(np.repeat(lote.trajectory, 2), lote.steps[:, 2:].reshape(-1), v.reshape(-1)):
        if not np.isnan(x):
            certo.setdefault((int(t), int(i)), []).append(x)
    gravado = {(t, i): m["surprise"] for _, _, t, i, m in servidor.a.medidas}
    assert gravado.keys() == certo.keys() and max(map(len, certo.values())) > 1
    for k, x in certo.items():
        assert gravado[k] == pytest.approx(np.mean(x), rel=1e-6)
    with pytest.raises(ValueError, match=r"\(64, 2\)"):
        db.report(lote, surprise=np.zeros((64, 3)))


def test_conexao_cai_no_meio_do_replay(db, servidor, epoca, acervo):
    uso = {"window": 4, "context": 2, "batch_size": 8, "batches": 5, "stride": 2}
    certo = list(db.replay(epoca, **uso))
    servidor.linhas, servidor.derrubar_lotes = 3, 2
    visto = list(db.replay(epoca, **uso))
    assert servidor.derrubar_lotes is None and [b.index for b in visto] == [0, 2, 4]
    assert all(np.array_equal(a.patches, b.patches) for a, b in zip(visto, certo, strict=True))
    # Se o sorteio de depois da queda for outro, a sequência não troca calada.
    servidor.derrubar_lotes = 1
    lotes = db.replay(epoca, window=4, context=2, batch_size=8)
    next(lotes)
    servidor._tabela = lambda b: ([(1, 0)], np.ones(1), "0" * 64)
    with pytest.raises(jepadb.TableChanged):
        list(zip(range(9), lotes))


def test_servidor_reinicia_no_meio_da_gravacao(db, servidor, epoca):
    z, _ = passos(1, 300)
    with db.record(epoca, source="cam") as t:
        for i, x in enumerate(z):
            if i == 200:
                t.flush()
                servidor.abertas.clear()
                servidor.cair_depois = 1
            t.append(x, ts=i)
    assert t.confirmed == 300
    assert np.array_equal(db.read(t.trajectory, epoca).patches, z)


def test_vetor_de_outro_modelo_e_recusado(db, epoca):
    import dataclasses

    outra = dataclasses.replace(epoca, weights={"shared": "0" * 64})
    with pytest.raises(jepadb.JepaError) as e:
        with db.record(outra, source="cam") as t:
            t.append(passos(1, 1)[0][0])
    assert e.value.code == "JEPA_E_SPACE_MISMATCH"


def test_encoder_colapsado_nao_vira_epoca(db):
    with pytest.raises(jepadb.JepaError, match="low_variance"):
        db.epoch(b"ruim", license="MIT", grid=(2, 2), dim=3, dtype="f16", reference=np.ones((50, 4, 3), np.float16))


def test_jepa_0009_r8_senha_errada(servidor, tmp_path):
    with jepadb.connect(f"grpc://127.0.0.1:{servidor.port}", token="outra-senha") as d:
        with pytest.raises(jepadb.JepaError) as e:
            d.status()
        assert e.value.code == "JEPA_E_AUTH"
        assert "outra-senha" not in str(e.value) and "outra-senha" not in repr(d)
    (tmp_path / "token").write_text(TOKEN + "\n")
    (tmp_path / "endpoint").write_text(f"grpc://127.0.0.1:{servidor.port}\n")
    with jepadb.connect(tmp_path) as d:
        assert d.status()["lsn"] == 0


def test_sem_servidor_e_sem_programa(tmp_path, monkeypatch):
    monkeypatch.delenv("JEPADB_BIN", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("sysconfig.get_path", lambda nome: str(tmp_path / nome))
    with pytest.raises(jepadb.Unreachable, match="jepadb serve"):
        jepadb.connect(tmp_path / "banco")
    # instalado pelo pip em um ambiente que ninguém ativou
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/jepadb").write_text("#!/bin/sh\necho fui eu\nexit 1\n")
    (tmp_path / "scripts/jepadb").chmod(0o755)
    with pytest.raises(jepadb.Unreachable, match="fui eu"):
        jepadb.connect(tmp_path / "banco")


def test_jepa_0009_r11_so_numpy_e_pyarrow():
    import subprocess
    import sys

    codigo = ("import sys; sys.modules['torch'] = sys.modules['jax'] = None; import jepadb; "
              "print(sorted(m.split('.')[0] for m in sys.modules if m.startswith(('torch.', 'jax.'))))")
    r = subprocess.run([sys.executable, "-c", codigo], cwd=jepadb.__path__[0] + "/..", capture_output=True, text=True)
    assert r.stdout.strip() == "[]", r.stderr


def test_jepa_0009_r13_a_epoca_e_o_conteudo_do_arquivo(db, tmp_path):
    forma = {"license": "MIT", "grid": (2, 2), "dim": 3, "dtype": "f16"}
    pesos = tmp_path / "encoder.pt"
    pesos.write_bytes(b"um")
    um = db.epoch(pesos, **forma)
    pesos.write_bytes(b"dois")  # o mesmo nome, com outros pesos
    dois = db.epoch(pesos, **forma)
    assert um.id != dois.id and um.name == dois.name == "encoder.pt"
    assert db.epoch(b"um", **forma).id == um.id
    with pytest.raises(FileNotFoundError):
        db.epoch("ijepa-v1", **forma)
    with pytest.raises(TypeError):
        db.epoch(**forma)
    assert [e.id for e in db.epochs()] == [um.id, dois.id]
    # Encoder de contexto e alvo diferentes: o papel precisa ser dito.
    par = db.epoch(b"um", target=b"dois", ema=True, **forma)
    assert par.roles == ("context", "target")
    with pytest.raises(ValueError, match="context, target"):
        db.record(par, source="cam")


class Rede:
    """Um fio entre o cliente e o servidor. Muda, ela não leva nada nem avisa ninguém, como
    um Wi-Fi que saiu do alcance. Quem se conecta depois disso passa."""

    def __init__(self, porta):
        self.porta, self.calado = porta, []
        self.ouvido = socket.create_server(("127.0.0.1", 0))
        self.endereco = "grpc://127.0.0.1:%d" % self.ouvido.getsockname()[1]
        threading.Thread(target=self._atende, daemon=True).start()

    def _atende(self):
        while True:
            try:
                de = self.ouvido.accept()[0]
            except OSError:
                return
            para, mudo = socket.create_connection(("127.0.0.1", self.porta)), threading.Event()
            self.calado.append(mudo)
            for a, b in ((de, para), (para, de)):
                threading.Thread(target=self._leva, args=(a, b, mudo), daemon=True).start()

    def _leva(self, de, para, mudo):
        try:
            while dado := de.recv(1 << 16):
                if not mudo.is_set():
                    para.sendall(dado)
            if not mudo.is_set():
                para.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def emudece(self):
        for m in self.calado:
            m.set()


def test_rede_que_emudece_nao_prende_ninguem(servidor, monkeypatch):
    """Sem ninguém fechar a conexão, só quem pergunta descobre que o outro lado sumiu."""
    monkeypatch.setattr(jepadb.client, "QUIET_S", 1, raising=False)
    rede = Rede(servidor.port)
    z, _ = passos(1, 300)
    feito = []

    def usa():
        with jepadb.connect(rede.endereco, token=TOKEN) as db:
            ep = nova_epoca(db)
            with db.record(ep, source="robô", key="a") as t:
                for x in z[:200]:
                    t.append(x)
                t.flush()
                rede.emudece()
                for x in z[200:]:
                    t.append(x)
            lotes = db.replay(ep, window=4, batch_size=8, batches=400)
            next(lotes)
            rede.emudece()
            feito.extend([t.confirmed, 1 + sum(1 for _ in lotes)])

    linha = threading.Thread(target=usa, daemon=True)
    linha.start()
    linha.join(40)
    rede.ouvido.close()
    assert feito == [300, 400]


def test_acao_de_outro_tamanho_e_recusada_na_hora(db, servidor, epoca):
    """Um número só caberia em qualquer tamanho, repetido, e ninguém notaria."""
    z, a = passos(1, 4)
    with db.record(epoca, source="cam") as t:
        t.append(z[0], proprio=[1, 2, 3])
        t.append(z[1], action=a[1])
        for errada in (0.5, [1, 2, 3]):
            with pytest.raises(ValueError, match="action"):
                t.append(z[2], action=errada)
        with pytest.raises(ValueError, match="proprio"):
            t.append(z[2], proprio=1)
        assert t.append(z[2], action=a[2]) == 2  # a recusada não ficou no lugar de ninguém
    assert t.confirmed == 3
    assert np.array_equal(db.read(t.trajectory, epoca).actions[1:], a[1:3])
