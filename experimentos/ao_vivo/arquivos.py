"""O script que faz, sobre arquivos, o que o JEPADB faz ao vivo. O mais simples que achamos honesto.

Um arquivo por trajetória, com registros de tamanho fixo acrescentados no fim. Quantos passos
há é o tamanho do arquivo dividido pelo do registro: um registro pela metade não conta. Cada
modelo tem a sua pasta, com o *hash* dos pesos no nome.
"""

import os
import time
from pathlib import Path

import numpy as np


def registro(patches, dim):
    return np.dtype([("z", np.float16, (patches, dim)), ("a", np.float32, 2)])


class Gravador:
    """Confirma no disco a cada 16 passos ou 200 ms, como o JEPADB."""

    def __init__(self, pasta, nome, tipo):
        pasta.mkdir(parents=True, exist_ok=True)
        self.tipo, self.junta, self.desde = tipo, [], 0.0
        self.f = os.open(pasta / f"{nome}.bin", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        # Quem morreu no meio pode ter deixado um registro pela metade.
        os.ftruncate(self.f, os.fstat(self.f).st_size // tipo.itemsize * tipo.itemsize)

    def append(self, z, a):
        r = np.empty((), self.tipo)
        r["z"], r["a"] = z, a
        self.desde = self.desde if self.junta else time.monotonic()
        self.junta.append(r)
        if len(self.junta) == 16 or time.monotonic() - self.desde > 0.2:
            self.flush()

    def flush(self):
        if self.junta:
            dados = memoryview(np.stack(self.junta)).cast("B")
            while dados:
                dados = dados[os.write(self.f, dados):]
            os.fsync(self.f)
            self.junta = []

    def close(self):
        self.flush()
        os.close(self.f)


class Leitor:
    """Sorteia janelas entre todas as que existem, e vê o que chegou a cada `refresh`."""

    def __init__(self, pasta, tipo, janela, lote, semente, olhar=True):
        self.pasta, self.tipo, self.w, self.n, self.olhar = pasta, tipo, janela, lote, olhar
        self.r, self.abertos = np.random.default_rng(semente), {}
        self.refresh()

    def refresh(self):
        passos = {}
        for f in os.scandir(self.pasta) if self.pasta.exists() else ():
            try:
                n = f.stat().st_size // self.tipo.itemsize
                if n >= self.w and len(self.abertos.get(f.name, ())) != n:
                    self.abertos[f.name] = np.memmap(f.path, self.tipo, "r", shape=n)
            except FileNotFoundError:  # apagado enquanto se olhava a pasta
                continue
            if n >= self.w:
                passos[f.name] = n
        self.abertos = {k: self.abertos[k] for k in passos}
        self.nomes = list(passos)
        self.ate = np.cumsum([n - self.w + 1 for n in passos.values()])

    def lote(self):
        z = np.empty((self.n, self.w, *self.tipo["z"].shape), np.float16)
        a = np.empty((self.n, self.w, 2), np.float32)
        de = []
        while len(de) < self.n:
            i = int(self.r.integers(self.ate[-1]))
            k = int(np.searchsorted(self.ate, i, "right"))
            i -= int(self.ate[k - 1]) if k else 0
            # O arquivo mapeado continua legível depois de apagado: é preciso olhar.
            if self.olhar and not os.path.exists(self.pasta / self.nomes[k]):
                self.refresh()
                continue
            r = self.abertos[self.nomes[k]][i:i + self.w]
            z[len(de)], a[len(de)] = r["z"], r["a"]
            de.append((self.nomes[k], i))
        return z, a, de


def apagar(pasta, nome):
    os.unlink(pasta / f"{nome}.bin")
    d = os.open(pasta, os.O_RDONLY)
    os.fsync(d)
    os.close(d)


def pasta_do_modelo(raiz, pesos):
    import hashlib

    return Path(raiz) / hashlib.sha256(pesos).hexdigest()[:16]
