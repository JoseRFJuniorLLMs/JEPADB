#!/usr/bin/env python3
"""Monta o que alguém baixa para usar o JEPADB sem compilar.

    python3 -I pacote/montar.py --binario target/release/jepadb --cliente jepadb-0.1.0-py3-none-any.whl --saida dist

Saem quatro arquivos, com o mesmo programa nos dois primeiros:

- `jepadb-VERSAO-linux-x86_64.tar.gz`: o servidor, para quem não usa Python;
- `jepadb_server-VERSAO-py3-none-manylinux_*.whl`: o servidor, para instalar com `pip`;
- `jepadb-VERSAO-py3-none-any.whl`: o cliente Python, que vem pronto;
- `SHA256SUMS`.

Nos dois do servidor vão a licença, as de tudo o que foi compilado junto, a lista de
componentes (SBOM, CycloneDX) e de que commit saiu. O mesmo commit e o mesmo programa dão
os mesmos bytes. Só usa a biblioteca padrão.
"""
import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import time
import tomllib
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ALVO = "x86_64-unknown-linux-gnu"
REPOSITORIO = "https://github.com/JoseRFJuniorLLMs/JEPADB"


def rodar(*cmd):
    return subprocess.run(cmd, cwd=RAIZ, check=True, capture_output=True, text=True).stdout


def componentes():
    """As crates compiladas dentro do programa, com as dependências de cada uma. As de teste e
    as de outros sistemas ficam de fora."""
    meta = json.loads(rodar("cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", ALVO))
    pacotes = {p["id"]: p for p in meta["packages"]}
    grafo = {n["id"]: [d["pkg"] for d in n["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
             for n in meta["resolve"]["nodes"]}
    raiz = next(i for i, p in pacotes.items() if p["name"] == "jepa-server")
    vistos, fila = set(), [raiz]
    while fila:
        i = fila.pop()
        if i not in vistos:
            vistos.add(i)
            fila += grafo[i]
    return raiz, {i: pacotes[i] for i in sorted(vistos, key=lambda i: (pacotes[i]["name"], pacotes[i]["version"]))}, grafo


def sbom(versao, commit, quando, raiz, pacotes, grafo):
    """A lista de componentes em CycloneDX 1.5."""
    somas = {(p["name"], p["version"]): p.get("checksum")
             for p in tomllib.loads((RAIZ / "Cargo.lock").read_text("utf-8"))["package"]}
    ref = lambda p: f"pkg:cargo/{p['name']}@{p['version']}"

    def um(p, tipo="library"):
        c = {"type": tipo, "bom-ref": ref(p), "name": p["name"], "version": p["version"], "purl": ref(p)}
        if p["license"]:
            # "MIT/Apache-2.0" é a escrita antiga de "MIT OR Apache-2.0"
            c["licenses"] = [{"expression": p["license"].replace("/", " OR ")}]
        if soma := somas.get((p["name"], p["version"])):
            c["hashes"] = [{"alg": "SHA-256", "content": soma}]
        if p.get("repository"):
            c["externalReferences"] = [{"type": "vcs", "url": p["repository"]}]
        return c

    corpo = json.dumps([ref(p) for p in pacotes.values()]).encode() + commit.encode()
    h = hashlib.sha256(corpo).hexdigest()
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "serialNumber": f"urn:uuid:{h[:8]}-{h[8:12]}-5{h[13:16]}-8{h[17:20]}-{h[20:32]}",
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(quando)),
            "component": {**um(pacotes[raiz], "application"), "name": "jepadb", "version": versao,
                          "externalReferences": [{"type": "vcs", "url": f"{REPOSITORIO}/tree/{commit}"}]},
        },
        "components": [um(p) for i, p in pacotes.items() if i != raiz],
        "dependencies": [{"ref": ref(p), "dependsOn": sorted({ref(pacotes[d]) for d in grafo[i]})}
                         for i, p in pacotes.items()],
    }


def licencas_de_terceiros(pacotes):
    """Os textos que as licenças mandam distribuir junto. Texto repetido sai uma vez só."""
    textos, sem, do_repositorio = {}, [], {}
    for p in pacotes.values():
        if p["source"] is None:
            continue
        nome = f"{p['name']} {p['version']}"
        achados = sorted(f for f in Path(p["manifest_path"]).parent.iterdir()
                         if f.is_file() and re.match(r"(?i)(licen[cs]e|copying|notice|copyright|unlicense)", f.name))
        if not achados:
            sem.append(p)
        for f in achados:
            texto = f.read_text("utf-8", "replace").strip()
            textos.setdefault(texto, []).append(f"{nome} ({f.name})")
            do_repositorio.setdefault((p["repository"], p["license"]), texto)
    apache = next(t for t in textos if "Apache License" in t[:200] and "Version 2.0, January 2004" in t[:300])
    for p in sem:
        # Quem esqueceu o arquivo: vale o de outra crate do mesmo repositório, ou o texto da Apache.
        texto = do_repositorio.get((p["repository"], p["license"])) or (apache if p["license"] == "Apache-2.0" else None)
        if texto is None:
            raise SystemExit(f"{p['name']} {p['version']}: {p['license']}, e não achei o texto da licença em {p['repository']}")
        textos[texto].append(f"{p['name']} {p['version']} (o pacote dela não traz o arquivo)")
    linhas = ["Programas de terceiros compilados dentro do jepadb, e as licenças deles.", ""]
    for p in pacotes.values():
        if p["source"] is not None:
            linhas.append(f"- {p['name']} {p['version']}: {p['license']}")
    for texto, de in textos.items():
        linhas += ["", "=" * 80, *de, "=" * 80, "", texto]
    return "\n".join(linhas) + "\n"


def glibc(binario):
    """A glibc mais nova que o programa pede: abaixo dela, ele não abre."""
    nomes = re.findall(rb"GLIBC_2\.(\d+)", Path(binario).read_bytes())
    return max(map(int, nomes))


def zipar(destino, arquivos, quando):
    """Um .whl: um zip com a lista dos arquivos e das somas dentro."""
    info = next(n for n in arquivos if n.endswith("/METADATA")).rsplit("/", 1)[0]
    registro = io.StringIO()
    w = csv.writer(registro, lineterminator="\n")
    for nome, (dados, _) in arquivos.items():
        soma = base64.urlsafe_b64encode(hashlib.sha256(dados).digest()).rstrip(b"=").decode()
        w.writerow([nome, f"sha256={soma}", len(dados)])
    w.writerow([f"{info}/RECORD", "", ""])
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for nome, (dados, modo) in {**arquivos, f"{info}/RECORD": (registro.getvalue().encode(), 0o644)}.items():
            i = zipfile.ZipInfo(nome, time.gmtime(quando)[:6])
            i.external_attr, i.compress_type = (0o100000 | modo) << 16, zipfile.ZIP_DEFLATED
            z.writestr(i, dados)


def empacotar(destino, pasta, arquivos, quando):
    with open(destino, "wb") as f, gzip.GzipFile("", "wb", 9, f, 0) as g, tarfile.open(fileobj=g, mode="w") as t:
        for nome, (dados, modo) in sorted(arquivos.items()):
            i = tarfile.TarInfo(f"{pasta}/{nome}")
            i.size, i.mode, i.mtime = len(dados), modo, quando
            t.addfile(i, io.BytesIO(dados))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--binario", required=True, type=Path)
    p.add_argument("--cliente", required=True, type=Path, help="o .whl de python/, feito com pip wheel")
    p.add_argument("--saida", required=True, type=Path)
    a = p.parse_args()

    versao = tomllib.loads((RAIZ / "Cargo.toml").read_text("utf-8"))["workspace"]["package"]["version"]
    do_cliente = tomllib.loads((RAIZ / "python/pyproject.toml").read_text("utf-8"))["project"]["version"]
    diz = rodar(str(a.binario.resolve()), "--version").strip()
    if {diz, f"jepadb {do_cliente}"} != {f"jepadb {versao}"} or f"-{versao}-" not in a.cliente.name:
        raise SystemExit(f"versões diferentes: Cargo.toml {versao}, programa {diz!r}, cliente {do_cliente}, {a.cliente.name}")
    commit = rodar("git", "rev-parse", "HEAD").strip()
    if rodar("git", "status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit("há mudança sem commit: o pacote diria que saiu de um código que não é o dele")
    quando = int(rodar("git", "show", "-s", "--format=%ct", "HEAD"))

    raiz, pacotes, grafo = componentes()
    terceiros = licencas_de_terceiros(pacotes)
    programa = a.binario.read_bytes()
    if len(programa) > 60 << 20:
        raise SystemExit(f"o programa tem {len(programa) >> 20} MiB: compile com CARGO_PROFILE_RELEASE_STRIP=symbols")
    le = lambda nome: (RAIZ / nome).read_bytes()
    juntos = {
        "LICENSE": le("LICENSE"), "GPL-EXCEPTION.md": le("GPL-EXCEPTION.md"),
        "THIRD-PARTY-LICENSES.txt": terceiros.encode(),
        "sbom.cdx.json": (json.dumps(sbom(versao, commit, quando, raiz, pacotes, grafo), indent=1, ensure_ascii=False) + "\n").encode(),
        "SOURCE.txt": f"jepadb {versao}\ncommit {commit}\nsource code: {REPOSITORIO}/tree/{commit}\n".encode(),
    }
    leia = le("pacote/README.md")

    a.saida.mkdir(parents=True, exist_ok=True)
    pasta = f"jepadb-{versao}-linux-x86_64"
    empacotar(a.saida / f"{pasta}.tar.gz", pasta,
              {"jepadb": (programa, 0o755), "README.md": (leia, 0o644), **{n: (d, 0o644) for n, d in juntos.items()}}, quando)

    etiqueta = f"py3-none-manylinux_2_{glibc(a.binario)}_x86_64"
    info = f"jepadb_server-{versao}.dist-info"
    metadados = (
        "Metadata-Version: 2.4\nName: jepadb-server\n" f"Version: {versao}\n"
        "Summary: The JEPADB server and command line, compiled for Linux x86-64\n"
        "License-Expression: GPL-2.0-only\n" + "".join(f"License-File: {n}\n" for n in juntos if n != "sbom.cdx.json" and n != "SOURCE.txt")
        + f"Project-URL: Repository, {REPOSITORIO}\nProject-URL: Source, {REPOSITORIO}/tree/{commit}\n"
        "Requires-Python: >=3.10\nDescription-Content-Type: text/markdown\n\n").encode() + leia
    roda = {
        f"jepadb_server-{versao}.data/scripts/jepadb": (programa, 0o755),
        f"{info}/METADATA": (metadados, 0o644),
        f"{info}/WHEEL": (f"Wheel-Version: 1.0\nGenerator: jepadb pacote/montar.py\nRoot-Is-Purelib: false\nTag: {etiqueta}\n".encode(), 0o644),
        f"{info}/SOURCE.txt": (juntos["SOURCE.txt"], 0o644),
        f"{info}/sboms/jepadb.cdx.json": (juntos["sbom.cdx.json"], 0o644),      # o lugar da PEP 770
        **{f"{info}/licenses/{n}": (juntos[n], 0o644) for n in ("LICENSE", "GPL-EXCEPTION.md", "THIRD-PARTY-LICENSES.txt")},
    }
    zipar(a.saida / f"jepadb_server-{versao}-{etiqueta}.whl", roda, quando)
    shutil.copyfile(a.cliente, a.saida / a.cliente.name)

    feitos = sorted(f for f in a.saida.iterdir() if f.name != "SHA256SUMS")
    (a.saida / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in feitos))
    for f in feitos:
        print(f"{f.stat().st_size / 1e6:6.1f} MB  {f.name}")
    print(f"{len(pacotes) - 1} componentes na lista; glibc 2.{glibc(a.binario)} ou mais nova")


if __name__ == "__main__":
    main()
