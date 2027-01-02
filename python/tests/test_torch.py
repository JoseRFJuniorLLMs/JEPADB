import numpy as np
import pytest
from conftest import nova_epoca, passos

import jepadb

torch = pytest.importorskip("torch")
from jepadb.torch import Replay  # noqa: E402

USO = {"window": 4, "context": 2, "batch_size": 8, "seed": 7}


@pytest.mark.parametrize("dtype", ["f16", "f32", "bf16"])
def test_lote_em_tensores_sem_copia_e_sem_aviso(db, dtype, recwarn):
    ep = nova_epoca(db, dtype=dtype)
    z, a = passos(1, 9, dtype=np.float32)
    with db.record(ep, source="cam") as t:
        for i in range(9):
            t.append(z[i], action=a[i] if i else None)
    lote = next(iter(Replay(db, ep, **USO)))
    assert lote.patches.dtype == {"f16": torch.float16, "f32": torch.float32, "bf16": torch.bfloat16}[dtype]
    assert lote.weight.dtype == torch.float32 and lote.trajectory.dtype == torch.int64
    certo = torch.from_numpy(z)[lote.steps]
    assert torch.allclose(lote.patches.float(), certo, rtol=2**-8, atol=0)
    assert not [w for w in recwarn if "writable" in str(w.message)]
    outro = lote.to("cpu")
    assert type(outro) is type(lote) and outro.index == lote.index


def test_a_mesma_sequencia_com_qualquer_numero_de_processos(db, epoca, acervo):
    dados = Replay(db, epoca, batches=11, **USO)
    assert len(dados) == 11
    sozinho = list(dados.loader())
    assert [b.index for b in sozinho] == list(range(11))
    for n in (1, 3):
        varios = list(dados.loader(num_workers=n))
        assert [b.index for b in varios] == list(range(11))
        for x, y in zip(sozinho, varios, strict=True):
            assert torch.equal(x.patches, y.patches) and torch.equal(x.weight, y.weight)
            assert torch.equal(x.trajectory, y.trajectory) and torch.equal(x.first_step, y.first_step)


def test_fork_e_recusado_em_vez_de_travar(db, epoca, acervo):
    with pytest.raises(RuntimeError, match="forkserver"):
        list(Replay(db, epoca, batches=4, **USO).loader(num_workers=1, multiprocessing_context="fork"))


def test_medida_em_tensor_volta_para_o_banco(db, servidor, epoca, acervo):
    dados = Replay(db, epoca, batches=2, **USO)
    for lote in dados.loader():
        erro = torch.rand(8, 2, requires_grad=True)
        db.report(lote, surprise=erro, uncertainty=erro.detach())
    assert servidor.a.medidas
    velho = dados.lsn
    assert dados.refresh(seed=8).lsn > velho
    with pytest.raises(TypeError):
        len(Replay(db, epoca, **USO))


def test_erro_do_banco_atravessa_o_processo(db, epoca):
    dados = Replay(db, epoca, batches=4, **USO)
    with pytest.raises(jepadb.JepaError, match="nenhuma janela") as e:
        list(dados.loader(num_workers=1))
    assert e.value.code == "JEPA_E_NOT_FOUND"
