"""O guia de uso (`docs/guide.md`) roda como está escrito, na ordem em que está escrito."""

import os
import re
import subprocess
from pathlib import Path

import pytest
from test_de_verdade import BINARIOS

GUIA = Path(__file__).resolve().parents[2] / "docs" / "guide.md"
BLOCO = re.compile(r"(<!-- not run: [^\n]+ -->\n)?```(python|bash)\n(.*?)```", re.S)


def test_o_guia_roda_como_esta_escrito(tmp_path, monkeypatch, capfd):
    texto = GUIA.read_text("utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JEPADB_BIN", str(BINARIOS[-1]))
    monkeypatch.setenv("PATH", f"{BINARIOS[-1].parent}{os.pathsep}{os.environ['PATH']}")
    nomes, rodados = {}, 0
    try:
        for m in BLOCO.finditer(texto):
            pulado, lingua, codigo = m.groups()
            if pulado:
                continue
            linha = texto[: m.start(3)].count("\n")
            if lingua == "python":
                # As linhas em branco fazem o erro apontar para a linha certa do guia.
                exec(compile("\n" * linha + codigo, str(GUIA), "exec"), nomes)
            else:
                r = subprocess.run(["bash", "-euc", codigo], capture_output=True, text=True)
                if r.returncode:
                    pytest.fail(f"guide.md, linha {linha + 1}:\n{codigo}\n{r.stdout}{r.stderr}")
            rodados += 1
    finally:
        if "db" in nomes:
            nomes["db"].close()
    assert rodados > 12, "o guia perdeu exemplos, ou o teste deixou de achá-los"
    assert capfd.readouterr().out.split() == ["4", "300", "JEPA_E_NOT_FOUND"]


def test_o_guia_explica_todo_erro():
    """Erro novo no servidor ou no cliente, sem linha no guia, aparece aqui."""
    raiz = GUIA.parents[1]
    fontes = [raiz / "crates/jepa-types/src/error.rs", raiz / "python/jepadb/client.py", raiz / "python/jepadb/errors.py"]
    existem = set(re.findall(r'"(JEPA_E_[A-Z_]+)"', "".join(f.read_text("utf-8") for f in fontes)))
    no_guia = set(re.findall(r"^\| `(JEPA_E_[A-Z_]+)`", GUIA.read_text("utf-8"), re.M))
    assert existem == no_guia
