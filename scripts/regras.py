#!/usr/bin/env python3
"""Confere o que a SPEC-002 e a SPEC-010 exigem do repositório, e falha se algo sair.

- nenhuma dependência do HeraclitusDB nem de git (JEPA-0011);
- só licença permissiva nas dependências (JEPA-0002-R2), e a nossa, que é a da
  decisão D1, em todas as crates daqui;
- nenhuma crate sem teste (JEPA-0002-R3) e nenhum `unsafe` (JEPA-0002-R4);
- nenhuma crate depende de outra em círculo (JEPA-0002-R1), e o Rust fixado é o
  que as crates declaram (JEPA-0002-R5);
- nenhuma dependência executa rede neural nem pede GPU (JEPA-0000-R4 e R7);
- todo requisito citado num teste existe numa spec, e todo requisito de uma spec
  tem teste ou está nas listas abaixo, com o motivo (JEPA-0010-R6).

Com `--requisitos`, lista os que não têm teste, e por quê.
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

# Quem roda modelo ou fala com placa de vídeo. O banco não faz nenhuma das duas coisas.
REDES = {
    "ash", "burn", "candle-core", "cubecl", "cudarc", "cust", "ndarray-linalg", "onnxruntime",
    "opencl3", "ort", "rustacuda", "tch", "tensorflow", "tract-core", "tract-onnx", "wgpu",
}

# Requisitos sem teste com o nome deles, e por quê.
AQUI = {
    "JEPA-0000-R4", "JEPA-0000-R7", "JEPA-0002-R1", "JEPA-0002-R2", "JEPA-0002-R3",
    "JEPA-0002-R4", "JEPA-0002-R5", "JEPA-0010-R6", "JEPA-0011-R5",
}
TRABALHO = {
    "JEPA-0010-R1": "a decisão fica em DECISOES",
    "JEPA-0010-R2": "quem publica um resultado confere",
    "JEPA-0010-R3": "quem revisa o texto confere",
    "JEPA-0010-R4": "quem compara com outro sistema confere",
    "JEPA-0010-R5": "a licença é conferida na fonte antes de baixar",
    "JEPA-0011-R6": "quem revisa compara com o código de lá",
    "JEPA-0011-R7": "a tabela de lições da SPEC-011 diz onde cada uma é cobrada",
}
ESPERA = {
    "JEPA-0000-R3": "busca aproximada, adaptador na busca e codec",
    "JEPA-0000-R8": "retenção de mídia, fase 5",
    "JEPA-0004-R1": "codec com previsão",
    "JEPA-0004-R2": "codec com perda",
    "JEPA-0004-R3": "codec com previsão",
    "JEPA-0004-R5": "codec com previsão",
    "JEPA-0004-R6": "compactação que recodifica; a de hoje copia byte a byte",
    "JEPA-0004-R7": "codec com perda",
    "JEPA-0004-R8": "codec com perda",
}


def circulo(pacotes):
    """Uma volta nas dependências entre as nossas crates, ou nada. As de teste não
    contam: o Cargo as aceita em círculo."""
    usa = {n: {d["name"] for d in p["dependencies"] if d["kind"] != "dev" and d["name"] in pacotes}
           for n, p in pacotes.items()}
    prontas = set()
    while len(prontas) < len(usa):
        mais = {n for n in usa if n not in prontas and usa[n] <= prontas}
        if not mais:
            return sorted(set(usa) - prontas)
        prontas |= mais
    return []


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

        if p["name"] in REDES:
            erros.append(f"{p['name']}: o banco não executa rede neural nem pede GPU")
    volta = circulo({p["name"]: p for p in meta["packages"] if p["id"] in nossas})
    if volta:
        erros.append(f"crates que dependem umas das outras em círculo: {', '.join(volta)}")
    fixado = re.search(r'channel = "([\d.]+)"', (RAIZ / "rust-toolchain.toml").read_text("utf-8"))
    for p in meta["packages"]:
        if p["id"] in nossas and not (fixado and p["rust_version"]
                                      and fixado[1].startswith(p["rust_version"])):
            erros.append(f"{p['name']}: declara o Rust {p['rust_version']}, e o fixado é outro")

    specs = set()
    for f in sorted((RAIZ / "docs/specs").glob("*.md")):
        specs |= set(re.findall(r"\*\*(JEPA-\d{4}-R\d+)\*\*", f.read_text("utf-8")))
    citados = {}
    fontes = [f for pasta in ("crates", "python") for ext in ("rs", "py")
              for f in (RAIZ / pasta).rglob(f"*.{ext}")]
    for crate in sorted((RAIZ / "crates").iterdir()):
        dela = [f for f in fontes if crate in f.parents and f.suffix == ".rs"]
        if not any("#[test]" in f.read_text("utf-8") for f in dela):
            erros.append(f"{crate.name}: crate sem teste")
    for f in fontes:
        texto = f.read_text("utf-8")
        if f.suffix == ".rs" and re.search(r"\bunsafe\s*(\{|fn|impl|trait)", texto):
            erros.append(f"{f.relative_to(RAIZ)}: unsafe")
        # Um teste pode citar mais de uma spec: jepa_0006_r9_jepa_0007_r13_...
        for nome in re.findall(r"(?:fn|def) (\w*jepa_\d{4}_r\d+\w*)", texto):
            for spec, rs in re.findall(r"jepa_(\d{4})((?:_r\d+)+)", nome):
                for r in re.findall(r"\d+", rs):
                    citados.setdefault(f"JEPA-{spec}-R{r}", f.relative_to(RAIZ))
    for r in sorted(set(citados) - specs):
        erros.append(f"{citados[r]}: cita {r}, que não existe nas specs")
    listas = [("conferido aqui", dict.fromkeys(AQUI, "")), ("regra de trabalho", TRABALHO),
              ("espera", ESPERA)]
    sem_teste = {r: (o_que, porque) for o_que, lista in listas for r, porque in lista.items()}
    for r in sorted(specs - set(citados) - set(sem_teste)):
        erros.append(f"{r}: sem teste. Escreva um que o cite no nome, ou diga o motivo no regras.py")
    for r in sorted(set(sem_teste) & set(citados)):
        erros.append(f"{r}: já tem teste em {citados[r]}; tire-o das listas do regras.py")
    for r in sorted(set(sem_teste) - specs):
        erros.append(f"{r}: está nas listas do regras.py, e não existe nas specs")

    print(f"{len(meta['packages']) - len(nossas)} dependências, {len(specs)} requisitos: "
          f"{len(citados)} com teste, {len(AQUI)} conferidos aqui, "
          f"{len(TRABALHO)} são regra de trabalho, {len(ESPERA)} esperam uma fase parada")
    if "--requisitos" in sys.argv:
        for r in sorted(sem_teste, key=lambda r: [int(n) for n in re.findall(r"\d+", r)]):
            print(r, *filter(None, sem_teste[r]), sep=": ")
    for e in erros:
        print("ERRO:", e)
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
