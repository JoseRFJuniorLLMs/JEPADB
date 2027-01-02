"""As notas só saem para a etiqueta certa, sem rascunho, e com endereços que existem."""

import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from notas import RAIZ, REPO, notas  # noqa: E402

# As notas mais novas do repositório, de verdade.
VERSAO = max((RAIZ / "docs/lancamentos").glob("*.*.*.md"), key=lambda p: [int(n) for n in p.stem.split(".")]).stem


@pytest.fixture
def copia(tmp_path):
    for d in ("docs", "crates", "experimentos", "pacote"):
        (tmp_path / d).symlink_to(RAIZ / d) if d != "docs" else shutil.copytree(RAIZ / d, tmp_path / d)
    (tmp_path / "python").mkdir()
    for f in ("Cargo.toml", "python/pyproject.toml"):
        shutil.copy(RAIZ / f, tmp_path / f)
    n = tmp_path / f"docs/lancamentos/{VERSAO}.md"
    n.write_text("".join(l for l in n.read_text("utf-8").splitlines(True) if not l.startswith("> **Draft")), "utf-8")
    (tmp_path / "dist").mkdir()
    for nome in re.findall(r"/releases/download/v[^/\s]+/(\S+)", n.read_text("utf-8")):
        (tmp_path / "dist" / nome).touch()
    return tmp_path


def test_notas_prontas_apontam_para_a_etiqueta(copia, monkeypatch):
    # Os atalhos da cópia levariam ao repositório; aqui só importa o endereço que sai.
    monkeypatch.setattr(Path, "resolve", lambda p: Path(__import__("os").path.normpath(p)))
    texto = notas(f"v{VERSAO}", copia / "dist", copia)
    assert f"]({REPO}/blob/v{VERSAO}/docs/guide.md)" in texto and "](.." not in texto and "Draft" not in texto


def test_etiqueta_de_outra_versao_nao_sai(copia):
    with pytest.raises(SystemExit, match="a etiqueta é v9.9.9"):
        notas("v9.9.9", copia / "dist", copia)


def test_rascunho_nao_sai(copia):
    n = copia / f"docs/lancamentos/{VERSAO}.md"
    n.write_text("# X\n\n> **Draft. Not published:** espera\n", "utf-8")
    with pytest.raises(SystemExit, match="rascunho"):
        notas(f"v{VERSAO}", copia / "dist", copia)


def test_endereco_quebrado_nao_sai(copia):
    (copia / f"docs/lancamentos/{VERSAO}.md").write_text("# X\n\n[a](../nada.md)\n", "utf-8")
    with pytest.raises(SystemExit, match="nada.md, que não existe"):
        notas(f"v{VERSAO}", copia / "dist", copia)


def test_arquivo_que_nao_vai_para_a_pagina_nao_sai(copia):
    um = sorted((copia / "dist").iterdir())[0]
    um.unlink()
    with pytest.raises(SystemExit, match=f"mandam baixar {re.escape(um.name)}"):
        notas(f"v{VERSAO}", copia / "dist", copia)
