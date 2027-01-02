"""Os exemplos pequenos rodam como estão, e cada um confere a própria resposta."""

import os
import subprocess
import sys
from pathlib import Path

from test_de_verdade import BINARIOS

PASTA = Path(__file__).resolve().parents[1]


def test_os_exemplos_pequenos_acertam_a_resposta():
    meio = {**os.environ, "JEPADB_BIN": str(BINARIOS[-1]), "PYTHONPATH": str(PASTA)}
    rodando = {
        nome: subprocess.Popen([sys.executable, str(PASTA / "examples" / f"{nome}.py")], env=meio, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for nome in ("car", "farm", "factory")
    }
    ditos = {nome: p.communicate(timeout=120)[0] for nome, p in rodando.items()}
    errados = {nome: ditos[nome] for nome, p in rodando.items() if p.returncode}
    assert not errados, "\n".join(f"{n}:\n{d}" for n, d in errados.items())
