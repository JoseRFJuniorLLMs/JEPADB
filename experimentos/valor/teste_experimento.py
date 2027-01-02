#!/usr/bin/env python3
"""Confere o sorteio do experimento contra a conta exata, e o relatório. python3 teste_experimento.py"""
import json
import types
from pathlib import Path

import numpy as np

import experimento as x


def falso(n=6000, semente=0):
    r = np.random.default_rng(semente)
    tam = r.integers(5, 60, 200)
    tam = tam[np.cumsum(tam) <= n]
    traj = np.repeat(np.arange(len(tam)), tam)
    m = len(traj)
    return types.SimpleNamespace(z=np.zeros(m), traj=traj, contato=r.random(m) < 0.05), np.arange(m), r


def frequencia(s, vivos, sinal, k=6000):
    i, w = s.lotes(vivos, k, sinal)
    return np.bincount(i.ravel(), minlength=len(vivos)) / i.size, i, w


def test_sorteio():
    d, vivos, r = falso()
    n = len(vivos)
    valor = r.gamma(2.0, 1.0, n)
    sinal = (valor.astype(np.float32), (valor * r.uniform(0.5, 1.5, n)).astype(np.float32))

    # A: todo passo com a mesma chance. B: toda trajetória com a mesma chance.
    f, _, _ = frequencia(x.Sorteio("A", d, 1, 0.6, 1.0), vivos, sinal)
    assert abs(f.std() / f.mean()) < 0.2
    f, _, _ = frequencia(x.Sorteio("B", d, 1, 0.6, 1.0), vivos, sinal)
    t = np.bincount(d.traj, f)
    assert np.allclose(t, 1 / len(t), rtol=0.1), (t.min(), t.max())

    # C com o peso inteiro estima a média uniforme; D, sem peso, não.
    certo = valor.mean()
    for b, beta in (("C", 1.0), ("D", 1.0)):
        _, i, w = frequencia(x.Sorteio(b, d, 1, 0.6, beta), vivos, sinal, 20000)
        est, peso = float((w * valor[i]).mean()), float(w.mean())
        print(f"{b}: média com peso {est:.4f}, certa {certo:.4f}, peso médio {peso:.4f}")
        assert abs(peso - 1) < 0.01 and w.max() < 64 / 13 + 0.01
        assert (abs(est / certo - 1) < 0.01) == (b == "C")

    # Uma fonte que tomaria quase toda a prioridade fica em 4 vezes a fatia dela.
    p = np.full(n, 0.01)
    p[d.traj == 7] = 1.0
    f = np.bincount(d.traj, x.limitar_fontes(p, d.traj))
    f /= f.sum()
    fatia = np.bincount(d.traj) / n
    assert abs(f[7] / fatia[7] - 4) < 1e-9 and np.allclose(f[:7] / fatia[:7], f[8] / fatia[8])
    assert np.allclose(x.limitar_fontes(np.ones(n), d.traj), 1)

    # As cotas do lote: 30 % vêm dos recentes, fora o que os outros trouxerem de lá.
    f, _, _ = frequencia(x.Sorteio("C", d, 1, 0.6, 0.7), vivos, sinal)
    assert f[-round(0.2 * n):].sum() > 19 / 64
    f, _, _ = frequencia(x.Sorteio("oraculo", d, 1, 0.6, 0.7), vivos, None)
    assert abs(f[d.contato].sum() - (0.5 + 0.5 * d.contato.mean())) < 0.01
    print("sorteio certo")


def recusa(linhas, bracos=x.BRACOS):
    """O que falta, segundo o relatório; None se ele aceita."""
    try:
        x.conferir(linhas, bracos)
    except SystemExit as e:
        return str(e)


def test_jepa_0010_r2_r3_r4_relatorio_recusa_medida_sem_origem():
    """A medida sai da saída bruta, com máquina, versão, dado, semente e comando, e um braço
    só é comparado com os que rodaram no mesmo mundo, na mesma máquina."""
    maquina = {k: "x" for k in x.ORIGEM}
    linha = {"cenario": "referencia", "semente": 1, "copia": {}, "erro": {b: {} for b in x.BRACOS}}
    assert recusa([{"maquina": maquina}, linha]) is None
    assert "a máquina" in recusa([linha])
    for k in x.ORIGEM:
        assert k in recusa([{"maquina": {**maquina, k: ""}}, linha])
    for k in ("cenario", "semente", "copia", "erro"):
        assert k in recusa([{"maquina": maquina}, {c: v for c, v in linha.items() if c != k}])
    sem = {**linha, "erro": {b: {} for b in x.BRACOS if b != "A"}}
    assert "o braço A" in recusa([{"maquina": maquina}, sem])

    # a saída bruta que está no repositório passa, e inclui o que não deu certo
    aqui = Path(__file__).parent / "resultados/bruto.jsonl"
    linhas = [json.loads(l) for l in aqui.read_text().splitlines()]
    assert recusa(linhas) is None
    assert {l["cenario"] for l in linhas if "erro" in l} >= {"referencia"}


if __name__ == "__main__":
    test_sorteio()
    test_jepa_0010_r2_r3_r4_relatorio_recusa_medida_sem_origem()
