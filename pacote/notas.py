#!/usr/bin/env python3
"""As notas de uma versão, prontas para a página de lançamento, ou o motivo de não lançar.

    python3 pacote/notas.py v0.1.0 dist/ > notas.md

Recusa se a etiqueta não for a versão do código, ou se as notas ainda forem rascunho: tirar
aquela linha é um ato de quem decide publicar. Os endereços passam a apontar para a etiqueta, e
o arquivo que as notas mandam baixar tem de ser um dos que vão para a página.
"""
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
REPO = "https://github.com/JoseRFJuniorLLMs/JEPADB"


def notas(etiqueta, dist, raiz=RAIZ):
    for onde in ("Cargo.toml", "python/pyproject.toml"):
        versao = re.search(r'^version = "(.+?)"', (raiz / onde).read_text("utf-8"), re.M)[1]
        if etiqueta != f"v{versao}":
            raise SystemExit(f"a etiqueta é {etiqueta}, e {onde} diz {versao}")
    pasta = raiz / "docs/lancamentos"
    texto = (pasta / f"{etiqueta[1:]}.md").read_text("utf-8")
    if re.search(r"^> \*\*Draft", texto, re.M):
        raise SystemExit("as notas ainda dizem que são rascunho")

    for de, nome in re.findall(r"/releases/download/([^/\s]+)/([^/\s)]+)", texto):
        if de != etiqueta or not (Path(dist) / nome).is_file():
            raise SystemExit(f"as notas mandam baixar {nome} da {de}, e isso não está em {dist}")

    def aponta(m):
        destino, _, parte = m[1].partition("#")
        if "://" in destino:
            return m[0]
        arquivo = (pasta / destino).resolve()
        if not arquivo.exists():
            raise SystemExit(f"as notas apontam para {destino}, que não existe")
        tipo = "tree" if arquivo.is_dir() else "blob"
        return f"]({REPO}/{tipo}/{etiqueta}/{arquivo.relative_to(raiz)}{'#' + parte if parte else ''})"

    return re.sub(r"\]\(([^)\s]+)\)", aponta, texto.split("\n", 1)[1].lstrip())


if __name__ == "__main__":
    print(notas(*sys.argv[1:3]), end="")
