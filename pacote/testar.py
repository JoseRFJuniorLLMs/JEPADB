#!/usr/bin/env python3
"""Instala o pacote numa máquina limpa, usa, derruba, confere e desinstala.

    python3 pacote/testar.py dist/ ["pyarrow==16.0.0" "numpy==1.24.4"]

Roda em qualquer Linux x86-64 com Python 3.10 ou mais novo. Precisa só do PyPI, para numpy e
pyarrow. Não pode haver Rust: se o pacote dependesse dele, ninguém veria.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

QUEDA = '''
import os, signal, sys, numpy as np, jepadb
pasta = sys.argv[1]
z = np.random.default_rng(0).standard_normal((600, 16, 16), dtype=np.float32)
with jepadb.connect(pasta) as db:
    ep = db.epoch(b"pesos", license="nossa", grid=(4, 4), dim=16, dtype="f32", reference=z[:256])
    with db.record(ep, source="robo", key="1") as t:
        for i, x in enumerate(z):
            t.append(x, action=None if i == 0 else [i, -i])
            if i == 300:
                t.flush()
                os.kill(db._server.pid, signal.SIGKILL)
    db.settle()
    p = db.read(t.trajectory, ep)
    assert (p.patches == z).all() and (p.actions[1:, 0] == np.arange(1, 600)).all()
    lotes = list(db.replay(ep, window=4, batch_size=32, batches=20, seed=3))
    for l in lotes:
        for n, i in enumerate(l.first_step):
            assert (l.patches[n] == z[i:i + 4]).all()
    assert db.verify()["ok"]
print("600 passos certos depois de matar o servidor no meio")
'''


def rodar(*cmd, **mais):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **mais)
    if r.returncode:
        raise SystemExit(f"FALHOU: {' '.join(map(str, cmd))}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def um(pasta, padrao):
    achados = list(pasta.glob(padrao))
    if len(achados) != 1:
        raise SystemExit(f"esperava um {padrao} em {pasta}, e há {len(achados)}")
    return achados[0]


def main():
    dist = Path(sys.argv[1]).resolve()
    # Só o que o sistema dá. Sem isto, uma variável da máquina esconderia um defeito.
    limpo = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/root"), "LANG": "C.UTF-8",
             **{k: v for k, v in os.environ.items() if k.lower().endswith("_proxy") or k.startswith(("PIP_", "SSL_", "REQUESTS_"))}}
    for p in ("cargo", "rustc"):
        if shutil.which(p, path=limpo["PATH"]):
            raise SystemExit(f"há {p} nesta máquina: ela não é limpa")
    print("sistema:", next(l for l in open("/etc/os-release") if l.startswith("PRETTY_NAME")).split("=")[1].strip(),
          "| Python", sys.version.split()[0], "|", os.confstr("CS_GNU_LIBC_VERSION"))

    somas = dict(reversed(l.split()) for l in (dist / "SHA256SUMS").read_text().splitlines())
    for nome, soma in somas.items():
        if hashlib.sha256((dist / nome).read_bytes()).hexdigest() != soma:
            raise SystemExit(f"{nome}: a soma não bate")
    if len(somas) != 3:
        raise SystemExit(f"esperava 3 arquivos em SHA256SUMS, e há {len(somas)}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(um(dist, "jepadb-*-linux-x86_64.tar.gz")) as t:
            t.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(tmp)
        solto = um(tmp, "jepadb-*-linux-x86_64")
        for nome in ("README.md", "LICENSE", "GPL-EXCEPTION.md", "THIRD-PARTY-LICENSES.txt", "sbom.cdx.json", "SOURCE.txt"):
            if not (solto / nome).stat().st_size:
                raise SystemExit(f"{nome} está vazio")
        lista = json.loads((solto / "sbom.cdx.json").read_text())
        nomes = {c["bom-ref"] for c in lista["components"]} | {lista["metadata"]["component"]["bom-ref"]}
        ligados = {r for d in lista["dependencies"] for r in [d["ref"], *d["dependsOn"]]}
        if not {"arrow-flight", "tonic", "jepa-wal"} <= {c["name"] for c in lista["components"]} or ligados != nomes:
            raise SystemExit("a lista de componentes está incompleta")
        if (sha := os.environ.get("GITHUB_SHA")) and sha not in (solto / "SOURCE.txt").read_text():
            raise SystemExit(f"SOURCE.txt não aponta para {sha}")

        rodar(sys.executable, "-m", "venv", tmp / "v")
        python, programa = tmp / "v/bin/python", tmp / "v/bin/jepadb"
        servidor, cliente = um(dist, "jepadb_server-*.whl"), um(dist, "jepadb-*-py3-none-any.whl")
        # O resto da linha de comando fixa versões, como `pyarrow==16.0.0`.
        rodar(python, "-m", "pip", "install", "-q", cliente, servidor, *sys.argv[2:], env=limpo)
        versao = rodar(programa, "--version", env=limpo).strip()
        if versao != rodar(solto / "jepadb", "--version", env=limpo).strip() or programa.read_bytes() != (solto / "jepadb").read_bytes():
            raise SystemExit("o programa do .whl não é o do .tar.gz")
        rodar(python, "-m", "pip", "check", env=limpo)
        print(f"instalado: {versao}, {programa.stat().st_size / 1e6:.0f} MB, {len(lista['components'])} componentes")

        # O exemplo do README, como está escrito, sem ativar o ambiente
        exemplo = re.search(r"```python\n(.*?)```", (solto / "README.md").read_text(), re.S)[1]
        uso = tmp / "uso"
        uso.mkdir()
        print("exemplo do README:", rodar(python, "-c", exemplo, cwd=uso, env=limpo).strip())
        print("sem Python:", rodar(solto / "jepadb", "verify", uso / "my-data", env=limpo).strip().splitlines()[-1])
        print(rodar(python, "-c", QUEDA, uso / "queda", env=limpo).strip())
        rodar(solto / "jepadb", "verify", uso / "queda", env=limpo)

        rodar(python, "-m", "pip", "uninstall", "-q", "-y", "jepadb", "jepadb-server", env=limpo)
        sobras = [f for f in (tmp / "v").rglob("*jepadb*")]
        if sobras or not (uso / "queda/token").exists():
            raise SystemExit(f"desinstalar deixou {sobras}, ou levou os dados")
    print("desinstalado sem sobras, e os dados ficaram")


if __name__ == "__main__":
    main()
