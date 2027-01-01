import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jepadb  # noqa: E402
from falso import TOKEN, Acervo, Falso  # noqa: E402


@pytest.fixture
def servidor():
    s = Falso(Acervo())
    yield s
    # Um teste que falhou pode deixar uma leitura aberta, e o servidor espera por ela.
    fim = threading.Thread(target=s.shutdown, daemon=True)
    fim.start()
    fim.join(3)


@pytest.fixture
def db(servidor):
    with jepadb.connect(f"grpc://127.0.0.1:{servidor.port}", token=TOKEN) as d:
        yield d


def passos(semente, n, patches=4, dim=3, dtype=np.float16):
    r = np.random.default_rng(semente)
    return r.normal(size=(n, patches, dim)).astype(dtype), r.normal(size=(n, 2)).astype(np.float32)


def nova_epoca(db, pesos=b"pesos", dtype="f16"):
    cenas, _ = passos(99, 256)
    return db.epoch(pesos, license="MIT", grid=(2, 2), dim=3, dtype=dtype, reference=cenas)


@pytest.fixture
def epoca(db):
    return nova_epoca(db)


@pytest.fixture
def acervo(db, epoca):
    """Três trajetórias, de 10, 20 e 30 passos."""
    guardado = {}
    for k in range(3):
        z, a = passos(k, 10 * (k + 1))
        with db.record(epoca, source=f"cam{k}", key="a", without_people=True) as t:
            for i in range(len(z)):
                t.append(z[i], action=a[i] if i else None, ts=1000 * i)
        guardado[t.trajectory] = (z, a)
    return guardado
