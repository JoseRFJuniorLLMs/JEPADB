#!/usr/bin/env python3
"""Confere o que a SPEC-002 e a SPEC-010 exigem do repositório, e falha se algo sair.

- nenhuma dependência do HeraclitusDB nem de git (JEPA-0011);
- só licença permissiva nas dependências (JEPA-0002-R2), e a nossa, que é a da
  decisão D1, em todas as crates daqui;
- nenhuma crate sem teste (JEPA-0002-R3) e nenhum `unsafe` (JEPA-0002-R4);
- todo requisito citado num teste existe numa spec (JEPA-0010-R6); se a spec
  ainda não tem requisito nenhum, é só aviso.

Com `--requisitos`, lista também os que ainda não têm teste.
Só usa a biblioteca padrão.
"""
import json
import pathlib
import re
import subprocess
import sys

RAIZ = pathlib.Path(__file__).resolve().parent.parent
NOSSA = "GPL-2.0-only"
ACEITAS = {
    "MIT", "MIT-0", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause",
    "BSD-3-Clause", "ISC", "Zlib", "CC0-1.0", "Unlicense", "Unicode-3.0", "0BSD",
    "BSL-1.0", "CDLA-Permissive-2.0",
}


def aceita(expr):
    """A expressão SPDX pode ser cumprida só com licenças da lista?"""
    expr = (expr or "").replace("/", " OR ")
    fichas = re.findall(r"\(|\)|AND|OR|[^\s()]+(?:\s+WITH\s+[^\s()]+)?", expr)
    pos = 0

    def termo():
        nonlocal pos
        ficha = fichas[pos]
        pos += 1
        if ficha == "(":
            v = ou()
            pos += 1
            return v
        return ficha in ACEITAS

    def e():
        nonlocal pos
        v = termo()
        while pos < len(fichas) and fichas[pos] == "AND":
            pos += 1
            v = termo() and v
        return v

    def ou():
        nonlocal pos
        v = e()
        while pos < len(fichas) and fichas[pos] == "OR":
            pos += 1
            v = e() or v
        return v

    return bool(fichas) and ou()


def citados_em(texto):
    """Os requisitos que os nomes dos testes citam. Um teste pode citar mais de uma spec:
    jepa_0006_r9_jepa_0007_r13_..."""
    return [f"JEPA-{spec}-R{r}"
            for nome in re.findall(r"(?:fn|def) (\w*jepa_\d{4}_r\d+\w*)", texto)
            for spec, rs in re.findall(r"jepa_(\d{4})((?:_r\d+)+)", nome)
            for r in re.findall(r"\d+", rs)]


def julgar(citados, specs):
    """(erros, avisos): o teste que cita requisito que não existe."""
    erros, avisos = [], []
    for r in sorted(set(citados) - specs):
        # Spec ainda sem nenhum requisito numerado: o teste chegou antes do texto.
        # Do primeiro requisito em diante, citar um que falta volta a ser erro.
        escrita = any(x.startswith(r[:10]) for x in specs)
        (erros if escrita else avisos).append(f"{citados[r]}: cita {r}, que não existe nas specs")
    return erros, avisos


def main():
    erros = []
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked"],
        cwd=RAIZ, check=True, capture_output=True, text=True).stdout)
    nossas = set(meta["workspace_members"])
    for p in meta["packages"]:
        if p["name"].startswith("heraclitus"):
            erros.append(f"{p['name']}: o JEPADB não depende do HeraclitusDB")
        if p["id"] in nossas:
            if p["license"] != NOSSA:
                erros.append(f"{p['name']}: a licença tem de ser {NOSSA}, e é {p['license']}")
            continue
        if not (p["source"] or "").startswith("registry+"):
            erros.append(f"{p['name']}: não vem do crates.io")
        if not aceita(p["license"]):
            erros.append(f"{p['name']} {p['version']}: licença fora da lista: {p['license']}")

    specs = set()
    for f in sorted((RAIZ / "docs/specs").glob("*.md")):
        specs |= set(re.findall(r"\*\*(JEPA-\d{4}-R\d+)\*\*", f.read_text("utf-8")))
    citados = {}
    fontes = [f for pasta in ("crates", "python", "experimentos", "scripts") for ext in ("rs", "py")
              for f in (RAIZ / pasta).rglob(f"*.{ext}")]
    for crate in sorted((RAIZ / "crates").iterdir()):
        dela = [f for f in fontes if crate in f.parents and f.suffix == ".rs"]
        if not any("#[test]" in f.read_text("utf-8") for f in dela):
            erros.append(f"{crate.name}: crate sem teste")
    for f in fontes:
        texto = f.read_text("utf-8")
        if f.suffix == ".rs" and re.search(r"\bunsafe\s*(\{|fn|impl|trait)", texto):
            erros.append(f"{f.relative_to(RAIZ)}: unsafe")
        for r in citados_em(texto):
            citados.setdefault(r, f.relative_to(RAIZ))
    mais, avisos = julgar(citados, specs)
    erros += mais

    print(f"{len(meta['packages']) - len(nossas)} dependências, "
          f"{len(citados)} de {len(specs)} requisitos com teste")
    if "--requisitos" in sys.argv:
        for r in sorted(specs - set(citados), key=lambda r: [int(n) for n in re.findall(r"\d+", r)]):
            print("sem teste:", r)
    for a in avisos:
        print("AVISO:", a)
    for e in erros:
        print("ERRO:", e)
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
