"""Lotes de replay direto no PyTorch.

    from jepadb.torch import Replay

    dados = Replay(db, ep, window=16, context=8, batch_size=32, batches=10_000, seed=7)
    for lote in dados.loader(num_workers=2, pin_memory=True):
        perda = (erro_por_janela(modelo, lote.patches, lote.actions) * lote.weight).mean()

A sequência de lotes é a mesma para a mesma semente, com qualquer `num_workers`:
cada processo pede ao banco os lotes que são dele, e o `DataLoader` os entrega na
ordem dos números.
"""

import uuid
import warnings
from dataclasses import fields

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from . import client


class Batch(client.Batch):
    """Um `jepadb.Batch` em tensores, com os mesmos campos."""

    @property
    def steps(self):
        """O número de cada passo, `(janelas, passos)`."""
        return self.first_step[:, None] + torch.arange(self.window, device=self.first_step.device)

    def _each(self, f):
        old = {k.name: getattr(self, k.name) for k in fields(self)}
        return Batch(**{k: f(v) if isinstance(v, torch.Tensor) else v for k, v in old.items()})

    def to(self, device, **kwargs):
        """Leva tudo para outro dispositivo."""
        return self._each(lambda t: t.to(device, **kwargs))

    def pin_memory(self):
        """O `DataLoader` chama isto quando `pin_memory=True`."""
        return self._each(torch.Tensor.pin_memory)


def to_torch(batch):
    """Um `jepadb.Batch` em tensores. Os vetores não são copiados; BF16 sai `bfloat16`."""
    out = {k.name: getattr(batch, k.name) for k in fields(batch)}
    for k, v in out.items():
        if not isinstance(v, np.ndarray):
            continue
        if k == "weight":
            v = v.astype(np.float32)  # a perda é float32; em float64 ela subiria junto
        elif v.dtype in (np.uint32, np.uint64):
            v = v.astype(np.int64)
        with warnings.catch_warnings():
            # A memória que veio da rede é marcada como só de leitura. Ela é só deste
            # lote, e ninguém mais a lê.
            warnings.filterwarnings("ignore", "The given NumPy array is not writable")
            v = torch.from_numpy(v)
        out[k] = v.view(torch.bfloat16) if v.dtype == torch.uint16 else v
    return Batch(**out)


class Replay(IterableDataset):
    """Lotes prontos para treinar. Cada item é um lote inteiro.

    Os argumentos são os de `Database.replay`. O acervo é o do momento em que se cria,
    até alguém chamar `refresh()`: é quando passos novos e medidas devolvidas passam a
    valer. `batches` é quantos lotes dá uma passada; `None` não acaba.
    """

    def __init__(self, db, epoch, *, batches=None, lsn=None, **replay):
        self._db, self._epoch, self._how = db, epoch, {"run": uuid.uuid4().hex, **replay}
        self.batches = batches
        self.lsn = db.status()["lsn"] if lsn is None else lsn

    def refresh(self, **replay):
        """Passa a usar o que há no banco agora. Aceita mudar argumentos, como `seed`."""
        self.lsn = self._db.status()["lsn"]
        self._how.update(replay)
        return self

    def __len__(self):
        if self.batches is None:
            raise TypeError("sem `batches`, a sequência não tem fim")
        return self.batches

    def __iter__(self):
        me = get_worker_info()
        first, stride = (me.id, me.num_workers) if me else (0, 1)
        for b in self._db.replay(
                self._epoch, batches=self.batches, lsn=self.lsn, first=first, stride=stride, **self._how):
            yield to_torch(b)

    def loader(self, num_workers=0, **kwargs):
        """Um `DataLoader` já certo para isto: o lote vem pronto do banco, e cada
        processo abre a própria conexão.

        Com mais de um processo, o seu programa precisa de `if __name__ == "__main__":`.
        O `fork` puro não serve: as linhas de execução do gRPC não passam por ele.
        """
        if num_workers and kwargs.get("multiprocessing_context") is None:
            kwargs["multiprocessing_context"] = "forkserver"
        return DataLoader(self, batch_size=None, num_workers=num_workers, **kwargs)

