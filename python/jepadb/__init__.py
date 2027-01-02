"""Cliente Python do JEPADB: latentes e trajetórias de modelos JEPA.

    import jepadb

    db = jepadb.connect("dados/")
    ep = db.epoch("encoder.pt", license="MIT", grid=(16, 16), dim=1024, dtype="f16")
    with db.record(ep, source="cam04") as t:
        for z, a, ts in camera:
            t.append(z, action=a, ts=ts)
    for lote in db.replay(ep, window=16, context=8, batch_size=32, seed=7):
        ...

A ligação com o PyTorch está em `jepadb.torch`.
"""

from .client import Batch, Bundle, Database, Epoch, Hits, Recorder, Steps, connect
from .errors import Busy, JepaError, TableChanged, Unreachable
from .wire import from_bf16, to_bf16

__all__ = [
    "Batch", "Bundle", "Busy", "Database", "Epoch", "Hits", "JepaError", "Recorder", "Steps", "TableChanged",
    "Unreachable", "connect", "from_bf16", "to_bf16",
]
__version__ = "0.1.0"
