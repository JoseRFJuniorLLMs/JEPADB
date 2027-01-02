#!/usr/bin/env python3
"""Confere o programa do segundo experimento com um conjunto de mentira. python3 teste_pusht.py"""
import tempfile
from pathlib import Path

import numpy as np

import pusht as p
import pusht_falso as f


def test_jepa_0010_r5_conjunto_so_entra_com_licenca_e_versao():
    with tempfile.TemporaryDirectory() as tmp:
        for licenca, versao in (("", "abc"), ("mit", " ")):
            try:
                p.preparar(tmp, Path(tmp) / "q.npz", licenca, versao)
            except SystemExit as e:
                assert "licença" in str(e)
            else:
                raise AssertionError("aceitou sem licença ou sem versão")


def test_programa_com_conjunto_de_mentira():
    # o bloco se mexeu? Contra a verdade, que o gerador sabe e o programa não vê.
    desenhar, verdade = f.desenhar, []
    f.desenhar = lambda ag, centro, ang, alvo: (verdade.append((*centro, ang)), desenhar(ag, centro, ang, alvo))[1]
    with tempfile.TemporaryDirectory() as tmp:
        f.gerar(tmp, 12)
        p.preparar(tmp, Path(tmp) / "q.npz", "nossa", "falso")
        q = {k: v for k, v in np.load(Path(tmp) / "q.npz").items()}
    f.desenhar, v, ep = desenhar, np.array(verdade), q["ep"]
    junto = ep[1:] == ep[:-1]
    andou = np.hypot(*np.diff(v[:, :2], axis=0).T) + 15 * np.abs(np.diff(v[:, 2]))
    disse = p.bloco_mexeu(q["ims"], q["estado"], ep)[:-1]
    print(f"bloco parado e visto em movimento: {disse[junto & (andou == 0)].mean():.3f}; "
          f"andou mais de 1 pixel e foi visto: {disse[junto & (andou > 1)].mean():.3f}")
    assert disse[junto & (andou == 0)].mean() < 0.02 and disse[junto & (andou > 1)].mean() > 0.95
    assert not disse[~junto].any()

    # as partes: a demonstração inteira cai de um lado só
    parte = p.parte_de(ep)
    assert all(len(set(parte[ep == e])) == 1 for e in range(12)) and len(set(parte)) == p.PARTES

    # a comparação: nenhuma transição sai da demonstração, e treino e teste não se tocam
    with tempfile.TemporaryDirectory() as tmp:
        n = len(ep)
        np.savez(Path(tmp) / "p.npz", z=np.zeros((n, 36, 32), np.float32), a=q["acao"], ep=ep, parte=parte,
                 teste=parte == 0, mexeu=np.r_[disse, False], estado=q["estado"], licenca=q["licenca"], versao=q["versao"])
        d, pil = p.DadosPushT(Path(tmp) / "p.npz"), p.DadosPushT(Path(tmp) / "p.npz", True)
    assert d.fonte == {"licenca": "nossa", "versao": "falso"}
    assert len(d.treino) + len(d.teste) == n - 12
    assert (ep[d.treino] == ep[d.treino + 1]).all() and (ep[d.teste] == ep[d.teste + 1]).all()
    assert not set(ep[d.treino]) & set(ep[d.teste]) and (ep[d.fim] == ep).all()

    assert set(parte[pil.teste]) == {1} and set(parte[pil.treino]) == {2, 3, 4}      # o piloto não vê o teste

    # a sonda: erra perto de zero quando a resposta está no latente, e não quando não está
    r = np.random.default_rng(0)
    z = r.normal(size=(4000, 4, 8)).astype(np.float32)
    teste = np.arange(4000) % 5 == 0
    y = 50 + 10 * np.stack([z[:, 0, 0] + 2 * z[:, 3, 5], z[:, 1, 1]], 1)
    solto = 50 + 10 * r.normal(size=(4000, 2))
    assert p.sonda(z, y, teste) < 0.5 and 10 < p.sonda(z, solto, teste) < 14
    print("programa do PushT certo")


def test_encoder_interrompido_da_o_mesmo():
    r = np.random.default_rng(0)
    ims, a = r.integers(0, 255, (60, 96, 96, 3), np.uint8), r.normal(size=(60, 2)).astype(np.float32)
    ep = np.repeat(np.arange(3), 20)
    pedido = ims, a, ep, ep < 2, 0
    z, pesos = p.treinar_encoder(*pedido, passos=4)
    troca = Path.replace

    def cai(de, para):
        troca(de, para)
        raise KeyboardInterrupt

    with tempfile.TemporaryDirectory() as tmp:
        andamento = Path(tmp) / "a.npz"
        Path.replace = cai                    # a máquina para logo depois do primeiro ponto guardado
        try:
            p.treinar_encoder(*pedido, passos=4, guardar=andamento, cada=2)
        except KeyboardInterrupt:
            pass
        finally:
            Path.replace = troca
        assert int(np.load(andamento)["feitos"]) == 2
        z2, pesos2 = p.treinar_encoder(*pedido, passos=4, guardar=andamento, cada=2)
    assert pesos == pesos2 and np.array_equal(z, z2)


if __name__ == "__main__":
    test_jepa_0010_r5_conjunto_so_entra_com_licenca_e_versao()
    test_programa_com_conjunto_de_mentira()
    test_encoder_interrompido_da_o_mesmo()
