#!/usr/bin/env python3
"""A comparação do JEPADB com arquivos. O desenho está em PLANO.md.

    cargo build --release -p jepa-server
    pip install './python[torch]' av h5py webdataset pylance
    python experimentos/arquivos/comparar.py rodar --pasta /caminho/com/10GB --saida experimentos/arquivos/resultados/bruto.jsonl
    python experimentos/arquivos/comparar.py relatar experimentos/arquivos/resultados/bruto.jsonl
"""

import argparse
import io
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

RAIZ = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RAIZ / "python"), str(RAIZ / "python/examples")]

import jepadb  # noqa: E402
from jepadb.torch import Replay  # noqa: E402

GRANDE = {"nome": "grande", "trajetorias": 48, "passos": 100, "grade": (16, 16), "dim": 384, "janela": 16, "lote": 8,
          "lotes": 80, "lotes_frio": 20}
PEQUENO = {"nome": "pequeno", "trajetorias": 400, "passos": 200, "grade": (6, 6), "dim": 64, "janela": 4, "lote": 64,
           "lotes": 400, "lotes_frio": 60}
IMAGEM, CORTE, GOP = 224, 14, 2


def forma(c):
    return c["grade"][0] * c["grade"][1], c["dim"]


# ── vídeo e encoder ─────────────────────────────────────────────────────────


class ViT(nn.Module):
    """O tamanho de um ViT-S/14. Pesos sorteados: o custo de rodar é o mesmo."""

    def __init__(self, dim=384):
        super().__init__()
        torch.manual_seed(0)
        self.corte = nn.Conv2d(3, dim, CORTE, CORTE)
        self.lugar = nn.Parameter(torch.randn(1, (IMAGEM // CORTE) ** 2, dim) * 0.02)
        camada = nn.TransformerEncoderLayer(dim, 6, 4 * dim, 0.0, "gelu", batch_first=True, norm_first=True)
        self.corpo = nn.TransformerEncoder(camada, 12, enable_nested_tensor=False)
        self.fim = nn.LayerNorm(dim)
        self.eval().to(torch.bfloat16)

    @torch.inference_mode()
    def forward(self, quadros):
        x = quadros.permute(0, 3, 1, 2).to(torch.bfloat16) / 127.5 - 1
        x = self.corte(x).flatten(2).transpose(1, 2) + self.lugar
        return self.fim(self.corpo(x)).to(torch.float16)


def gravar_video(caminho, quadros):
    import av

    with av.open(str(caminho), "w") as f:
        s = f.add_stream("libx264", rate=10, options={"crf": "18", "g": str(GOP), "bf": "0"})
        s.cctx.width = s.cctx.height = IMAGEM
        s.cctx.pix_fmt = "yuv420p"
        for q in quadros:
            for p in s.encode(av.VideoFrame.from_ndarray(q, format="rgb24")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)


def ler_video(caminho, de, n):
    import av

    with av.open(str(caminho)) as f:
        s = f.streams.video[0]
        s.cctx.thread_type = "AUTO"
        passo = 1 / (s.average_rate * s.time_base)
        f.seek(int(de * passo), stream=s)
        fora = []
        for q in f.decode(s):
            if round(q.pts / passo) >= de:
                fora.append(q.to_ndarray(format="rgb24"))
                if len(fora) == n:
                    return np.stack(fora)
    raise ValueError(f"{caminho}: faltam quadros a partir de {de}")


# ── guardar ─────────────────────────────────────────────────────────────────


def no_disco(pasta):
    """Espera tudo o que está na pasta chegar ao disco."""
    for f in [*pasta.rglob("*"), pasta]:
        d = os.open(f, os.O_RDONLY)
        os.fsync(d)
        os.close(d)


def guardar_npy(pasta, c, dados, feito=lambda k: None):
    for k, (z, a) in enumerate(dados):
        np.save(pasta / f"{k:05}.npy", z)
        np.save(pasta / f"{k:05}.acao.npy", a)
        feito(k)


def guardar_hdf5(pasta, c, dados, feito=lambda k: None, flush=False):
    import h5py

    with h5py.File(pasta / "tudo.h5", "w") as f:
        for k, (z, a) in enumerate(dados):
            f.create_dataset(f"{k}/z", data=z)
            f.create_dataset(f"{k}/a", data=a)
            if flush:
                f.flush()
            feito(k)


def guardar_hdf5_flush(pasta, c, dados, feito=lambda k: None):
    guardar_hdf5(pasta, c, dados, feito, flush=True)


def guardar_webdataset(pasta, c, dados, feito=lambda k: None):
    import webdataset as wds

    w = c["janela"]
    with wds.ShardWriter(str(pasta / "%05d.tar"), maxsize=256 << 20, maxcount=1 << 20, verbose=0) as f:
        for k, (z, a) in enumerate(dados):
            for i in range(0, len(z) - w + 1, w):
                f.write({"__key__": f"{k:05}-{i:05}", "z.npy": z[i:i + w], "a.npy": a[i:i + w]})
            feito(k)


def esquema_parquet(c):
    import pyarrow as pa

    # Bytes de tamanho fixo. Como lista de `float16`, ler uma janela saiu perto de 8 vezes mais lento.
    p, d = forma(c)
    return pa.schema([("trajetoria", pa.int32()), ("passo", pa.int32()), ("z", pa.binary(p * d * 2)), ("a", pa.binary(8))])


def guardar_parquet(pasta, c, dados, feito=lambda k: None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    e = esquema_parquet(c)
    with pq.ParquetWriter(pasta / "tudo.parquet", e, compression="none", use_dictionary=False,
                          write_statistics=False) as f:
        for k, (z, a) in enumerate(dados):
            n = len(z)
            cols = [pa.array(np.full(n, k, np.int32)), pa.array(np.arange(n, dtype=np.int32)),
                    *(pa.FixedSizeBinaryArray.from_buffers(pa.binary(v[0].nbytes), n, [None, pa.py_buffer(v)]) for v in (z, a))]
            f.write_table(pa.table(cols, schema=e), row_group_size=16)
            feito(k)


def em_lotes(c, k, z, a):
    """Uma trajetória como `RecordBatch`, com o vetor em lista de `float16` de tamanho fixo."""
    import pyarrow as pa

    def lista(v):
        return pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v[0].size)

    n = len(z)
    return pa.record_batch([pa.array(np.full(n, k, np.int32)), pa.array(np.arange(n, dtype=np.int32)), lista(z), lista(a)],
                           ["trajetoria", "passo", "z", "a"])


def guardar_arrow(pasta, c, dados, feito=lambda k: None):
    """Arrow IPC: um `RecordBatch` por trajetória, em um arquivo só."""
    import pyarrow as pa

    f = None
    for k, (z, a) in enumerate(dados):
        b = em_lotes(c, k, z, a)
        f = f or pa.ipc.new_file(pasta / "tudo.arrow", b.schema)
        f.write(b)
        feito(k)
    f.close()


def guardar_lance(pasta, c, dados, feito=None):
    """O formato do LanceDB. Com `feito`, uma adição por trajetória; sem ele, tudo de uma vez."""
    import lance
    import pyarrow as pa

    lotes = (em_lotes(c, k, z, a) for k, (z, a) in enumerate(dados))
    if feito is None:
        primeiro = next(lotes)
        todos = (b for g in ((primeiro,), lotes) for b in g)
        lance.write_dataset(pa.RecordBatchReader.from_batches(primeiro.schema, todos), pasta / "tudo.lance")
        return
    for k, b in enumerate(lotes):
        lance.write_dataset(pa.Table.from_batches([b]), pasta / "tudo.lance", mode="append" if k else "create")
        feito(k)


def abrir_jepadb(pasta, c):
    db = jepadb.connect(pasta)
    ep = db.epoch(b"pesos da comparacao", license="nossa", grid=c["grade"], dim=c["dim"], dtype="f16")
    if next(e for e in db.status()["epochs"] if e["epoch"] == ep.id)["state"] == "registered":
        db.approve(ep, person="comparar.py", why="medida de velocidade")
    return db, ep


def guardar_jepadb(pasta, c, dados, feito=lambda k: None, claro=True):
    db, ep = abrir_jepadb(pasta, c)
    with db:
        for k, (z, a) in enumerate(dados):
            with db.record(ep, source="camera", key=str(k), without_people=claro) as t:
                for i in range(len(z)):
                    t.append(z[i], action=a[i], ts=i)
            feito(k)


def guardar_jepadb_cifrado(pasta, c, dados, feito=lambda k: None):
    guardar_jepadb(pasta, c, dados, feito, claro=False)


# ── ler ─────────────────────────────────────────────────────────────────────


class Janelas(Dataset):
    """Um lote por item: janelas sorteadas, montadas direto na memória final."""

    def __init__(self, pasta, c, lotes, semente):
        self.pasta, self.c, self.lotes, self.semente = pasta, c, lotes, semente

    def __len__(self):
        return self.lotes

    def sortear(self, n):
        c, r = self.c, np.random.default_rng([self.semente, n])
        return r.integers(0, c["trajetorias"], c["lote"]), r.integers(0, c["passos"] - c["janela"] + 1, c["lote"])

    def __getitem__(self, n):
        c = self.c
        ks, de = self.sortear(n)
        z = np.empty((c["lote"], c["janela"], *forma(c)), np.float16)
        a = np.empty((c["lote"], c["janela"], 2), np.float32)
        for j, (k, i) in enumerate(zip(ks, de)):
            self.ler(int(k), int(i), z[j], a[j])
        return torch.from_numpy(z), torch.from_numpy(a), torch.from_numpy(ks), torch.from_numpy(de)


class Npy(Janelas):
    def ler(self, k, i, z, a):
        if not hasattr(self, "abertos"):
            self.abertos = {}
        if k not in self.abertos:
            self.abertos[k] = [np.load(self.pasta / f"{k:05}{s}", mmap_mode="r") for s in (".npy", ".acao.npy")]
        mz, ma = self.abertos[k]
        z[:], a[:] = mz[i:i + len(z)], ma[i:i + len(z)]


class Hdf5(Janelas):
    def ler(self, k, i, z, a):
        import h5py

        if not hasattr(self, "f"):
            self.f = h5py.File(self.pasta / "tudo.h5", "r")
        quais = np.s_[i:i + len(z)]
        self.f[f"{k}/z"].read_direct(z, quais)
        self.f[f"{k}/a"].read_direct(a, quais)


class Parquet(Janelas):
    def ler(self, k, i, z, a):
        import pyarrow.parquet as pq

        if not hasattr(self, "f"):
            self.f = pq.ParquetFile(self.pasta / "tudo.parquet", memory_map=True)
            self.por = -(-self.c["passos"] // 16)  # cada trajetória começa um grupo de linhas
        n = len(z)
        g = range(k * self.por + i // 16, k * self.por + (i + n - 1) // 16 + 1)
        t = self.f.read_row_groups(list(g), columns=["z", "a"], use_threads=False).combine_chunks()
        for nome, para in (("z", z), ("a", a)):
            para[:] = np.frombuffer(t[nome].chunk(0).buffers()[1], para.dtype).reshape(-1, *para.shape[1:])[i % 16:i % 16 + n]


class Arrow(Janelas):
    def ler(self, k, i, z, a):
        import pyarrow as pa

        if not hasattr(self, "f"):
            self.f, self.lotes_dele = pa.ipc.open_file(pa.memory_map(str(self.pasta / "tudo.arrow"))), {}
        if k not in self.lotes_dele:
            b = self.f.get_batch(k)
            self.lotes_dele[k] = [b[n].flatten().to_numpy().reshape(len(b), *v.shape[1:]) for n, v in (("z", z), ("a", a))]
        mz, ma = self.lotes_dele[k]
        z[:], a[:] = mz[i:i + len(z)], ma[i:i + len(z)]


class Lance(Janelas):
    """Um `take` por lote, que é como o Lance lê linhas ao acaso."""

    def __getitem__(self, n):
        import lance

        c, w = self.c, self.c["janela"]
        if not hasattr(self, "f"):
            self.f = lance.dataset(self.pasta / "tudo.lance")
        ks, de = self.sortear(n)
        linhas = (ks[:, None] * c["passos"] + de[:, None] + np.arange(w)).reshape(-1)
        t = self.f.take(linhas, columns=["z", "a"]).combine_chunks()
        z, a = (t[n].chunk(0).flatten().to_numpy() for n in ("z", "a"))
        return (torch.from_numpy(z.reshape(len(ks), w, *forma(c)).copy()), torch.from_numpy(a.reshape(len(ks), w, 2).copy()),
                torch.from_numpy(ks), torch.from_numpy(de))


class WebDataset(IterableDataset):
    def __init__(self, pasta, c, lotes, semente):
        self.pasta, self.c, self.lotes, self.semente = pasta, c, lotes, semente

    def __len__(self):
        return self.lotes

    def __iter__(self):
        import webdataset as wds

        quais = sorted(map(str, self.pasta.glob("*.tar")))
        c, info = self.c, torch.utils.data.get_worker_info()
        cota = self.lotes // info.num_workers if info else self.lotes
        d = wds.WebDataset(quais, shardshuffle=len(quais), seed=self.semente, empty_check=False,
                           workersplitter=wds.split_by_worker if len(quais) >= 2 else None)
        d = d.repeat().shuffle(100, seed=self.semente).decode().to_tuple("__key__", "z.npy", "a.npy")
        feitos, ks, zs, acs = 0, [], [], []
        for chave, z, a in d:
            ks.append(chave), zs.append(z), acs.append(a)
            if len(ks) == c["lote"]:
                k, i = np.array([[int(x) for x in s.split("-")] for s in ks]).T
                yield (torch.from_numpy(np.stack(zs)), torch.from_numpy(np.stack(acs)), torch.from_numpy(k),
                       torch.from_numpy(i))
                feitos, ks, zs, acs = feitos + 1, [], [], []
                if feitos == cota:
                    return


class Video(Janelas):
    """Só decodifica. O *encoder* roda no processo principal, como rodaria na GPU."""

    def __getitem__(self, n):
        c = self.c
        r = np.random.default_rng([self.semente, n])
        ks = r.integers(0, c["trajetorias"], c["lote"])
        de = r.integers(0, c["passos"] - c["janela"] + 1, c["lote"])
        return torch.from_numpy(np.concatenate([ler_video(self.pasta / f"{k:05}.mp4", int(i), c["janela"])
                                                for k, i in zip(ks, de)]))


ARQUIVOS = {
    "npy": (guardar_npy, Npy), "hdf5": (guardar_hdf5, Hdf5), "webdataset": (guardar_webdataset, WebDataset),
    "parquet": (guardar_parquet, Parquet), "arrow ipc": (guardar_arrow, Arrow), "lance": (guardar_lance, Lance),
    "jepadb": (guardar_jepadb, None),
    "jepadb cifrado": (guardar_jepadb_cifrado, None),
}


def esfriar(pasta):
    """Tira os arquivos da memória do sistema."""
    os.sync()
    for f in pasta.rglob("*"):
        if f.is_file():
            d = os.open(f, os.O_RDONLY)
            os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(d)


def esquentar(pasta):
    for f in pasta.rglob("*"):
        if f.is_file():
            with open(f, "rb", 0) as h:
                while h.read(64 << 20):
                    pass


def medir(loader):
    """Lotes por segundo em regime: sem o começo, em que os processos sobem, nem o fim,
    em que os lotes já estavam prontos."""
    adiantados = 2 * loader.num_workers
    it = iter(loader)
    for _ in range(1 + adiantados):
        next(it)
    t, n = time.perf_counter(), len(loader) - 1 - 2 * adiantados
    for _ in range(n):
        next(it)
    taxa = n / (time.perf_counter() - t)
    for _ in it:
        pass
    return taxa


class Caminho:
    """Um jeito de guardar, pronto para ler. O servidor do JEPADB sobe uma vez só."""

    def __init__(self, nome, pasta, c):
        self.nome, self.pasta, self.c = nome, pasta, c
        if nome.startswith("jepadb"):
            self.db, self.ep = abrir_jepadb(pasta, c)

    def loader(self, lotes, semente, processos=0):
        c = self.c
        if self.nome.startswith("jepadb"):
            d = Replay(self.db, self.ep, window=c["janela"], context=1, batch_size=c["lote"], batches=lotes, seed=semente)
            return d.loader(num_workers=processos)
        d = ARQUIVOS[self.nome][1](self.pasta, c, lotes, semente)
        return carregador(d, processos)

    def conferir(self, dados):
        """Os lotes são iguais, bit a bit, ao que foi gravado?"""
        w, ordem = self.c["janela"], {}
        if self.nome.startswith("jepadb"):
            claro = "cifrado" not in self.nome
            for k in range(len(dados)):
                ordem[self.db.record(self.ep, source="camera", key=str(k), without_people=claro).trajectory] = k
        for lote in self.loader(12, 1):
            if ordem:
                ks, de, zs, acs = [ordem[int(t)] for t in lote.trajectory], lote.first_step, lote.patches, lote.actions
            else:
                zs, acs, ks, de = lote
            for z, a, k, i in zip(zs.numpy(), acs.numpy(), ks, de):
                z0, a0 = (v[int(i):int(i) + w] for v in dados[int(k)])
                assert np.array_equal(z, z0) and np.array_equal(a, a0), f"{self.nome}: janela diferente da gravada"

    def fechar(self):
        if self.nome.startswith("jepadb"):
            self.db.close()


def carregador(d, processos):
    return DataLoader(d, batch_size=None, num_workers=processos,
                      **({"multiprocessing_context": "forkserver"} if processos else {}))


# ── queda ───────────────────────────────────────────────────────────────────


def ruido(c, ate=None):
    """Trajetórias que se refazem iguais em outro processo, sem passar por arquivo."""
    for k in range(ate or c["trajetorias"]):
        r = np.random.default_rng([7, k])
        yield (r.standard_normal((c["passos"], *forma(c)), np.float32).astype(np.float16),
               r.standard_normal((c["passos"], 2), np.float32))


QUEDA = {**PEQUENO, "trajetorias": 100}


def gravar_ate_morrer(nome, pasta):
    """Roda em outro processo: diz cada trajetória que deu por gravada."""
    f = guardar_hdf5_flush if nome == "hdf5 com flush" else ARQUIVOS[nome][0]
    f(Path(pasta), QUEDA, ruido(QUEDA), lambda k: print(k, flush=True))


def sobrou(nome, pasta, ditas):
    """Quantas das trajetórias dadas por gravadas se leem certas."""
    import h5py
    import pyarrow.parquet as pq

    certas, c = 0, QUEDA
    try:
        if nome.startswith("hdf5"):
            f = h5py.File(pasta / "tudo.h5", "r")
        elif nome == "parquet":
            f = pq.ParquetFile(pasta / "tudo.parquet")
        elif nome == "arrow ipc":
            import pyarrow as pa

            f = pa.ipc.open_file(pasta / "tudo.arrow")
        elif nome == "lance":
            import lance

            f = lance.dataset(pasta / "tudo.lance")
        elif nome.startswith("jepadb"):
            db, ep = abrir_jepadb(pasta, c)
        elif nome == "webdataset":
            tem = {}
            for t in pasta.glob("*.tar"):
                with tarfile.open(t) as tar:
                    try:
                        for m in tar:
                            if m.name.endswith(".z.npy"):
                                tem[m.name.split(".")[0]] = np.load(io.BytesIO(tar.extractfile(m).read()))
                    except (tarfile.ReadError, EOFError, ValueError, OSError):
                        pass  # o fim cortado; o que veio antes vale
    except Exception as e:
        return 0, f"{type(e).__name__}: {str(e)[:120]}"
    for k, (z, _) in enumerate(ruido(c, ditas)):
        try:
            if nome == "npy":
                v = np.load(pasta / f"{k:05}.npy")
            elif nome.startswith("hdf5"):
                v = f[f"{k}/z"][:]
            elif nome == "parquet":
                por = -(-c["passos"] // 16)
                v = f.read_row_groups(list(range(k * por, (k + 1) * por)), ["z"]).combine_chunks()["z"].chunk(0)
                v = np.frombuffer(v.buffers()[1], np.float16).reshape(z.shape)
            elif nome == "arrow ipc":
                v = f.get_batch(k)["z"].flatten().to_numpy().reshape(z.shape)
            elif nome == "lance":
                v = f.take(range(k * c["passos"], (k + 1) * c["passos"]), ["z"])["z"].combine_chunks()
                v = v.flatten().to_numpy().reshape(z.shape)
            elif nome == "webdataset":
                v = np.concatenate([tem[f"{k:05}-{i:05}"] for i in range(0, c["passos"], c["janela"])])
            else:
                t = db.record(ep, source="camera", key=str(k), without_people="cifrado" not in nome)
                v = db.read(t.trajectory, ep).patches
            certas += np.array_equal(v, z)
        except Exception:
            pass
    if nome.startswith("jepadb"):
        db.close()
    return int(certas), ""


def medir_queda(nome, pasta, v):
    """Mata quem grava logo depois da trajetória 60, em um momento sorteado."""
    p = subprocess.Popen([sys.executable, __file__, "gravar-ate-morrer", nome, str(pasta)], stdout=subprocess.PIPE,
                         text=True, start_new_session=True)
    ditas = 0
    for linha in p.stdout:
        ditas = int(linha) + 1
        if ditas == 60:
            time.sleep(np.random.default_rng(v).uniform(0, 0.05))
            # Mata o grupo todo: no caso do JEPADB, o servidor também.
            os.killpg(p.pid, signal.SIGKILL)
            break
    resto = [int(x) for x in p.stdout.read().split()]
    p.wait()
    ditas = max([ditas, *(x + 1 for x in resto)])
    certas, erro = sobrou(nome, pasta, ditas)
    return {"ditas": ditas, "certas": certas, "erro": erro}


# ── gravar várias ao mesmo tempo ─────────────────────────────────────────────


def medir_gravadores(pasta, c, dados, juntos):
    """Trajetórias por segundo, com tantas sendo gravadas ao mesmo tempo."""
    from concurrent.futures import ThreadPoolExecutor

    n = 100 if juntos == 1 else len(dados)
    db, ep = abrir_jepadb(pasta, c)

    def uma(k):
        z, a = dados[k]
        with db.record(ep, source="camera", key=str(k), without_people=True) as t:
            for i in range(len(z)):
                t.append(z[i], action=a[i], ts=i)

    with db, ThreadPoolExecutor(juntos) as fila:
        t = time.perf_counter()
        list(fila.map(uma, range(n)))
        return n / (time.perf_counter() - t)


def medir_npy_com_fsync(pasta, c, dados):
    """O mesmo para `.npy`, com cada arquivo no disco antes do próximo."""
    t = time.perf_counter()
    for k, par in enumerate(dados):
        for nome, v in zip(("z", "a"), par):
            with open(pasta / f"{k}.{nome}.npy", "wb") as f:
                np.save(f, v)
                f.flush()
                os.fsync(f.fileno())
    return len(dados) / (time.perf_counter() - t)


# ── rodar ───────────────────────────────────────────────────────────────────


def rodar(op):
    os.environ.setdefault("JEPADB_BIN", str(RAIZ / "target/release/jepadb"))
    if op.ensaio:
        GRANDE.update(trajetorias=8, lotes=12, lotes_frio=12)
        PEQUENO.update(trajetorias=40, lotes=20, lotes_frio=12)
    saida = open(op.saida, "a", buffering=1)

    def anota(**k):
        saida.write(json.dumps(k, ensure_ascii=False) + "\n")
        print(json.dumps(k, ensure_ascii=False), flush=True)

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "")
    versoes = {m: __import__(m).__version__ for m in ("torch", "numpy", "pyarrow", "h5py", "webdataset", "lance", "av")}
    anota(medida="maquina", commit=git, cpu=cpu, nucleos=os.cpu_count(), python=platform.python_version(), **versoes,
          memoria_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1), quando=time.strftime("%F %T"))

    def nova(nome):
        p = Path(op.pasta) / nome.replace(" ", "-")
        shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)
        return p

    if "queda" in op.partes:
        for nome in [*op.caminhos, *(["hdf5 com flush"] if "hdf5" in op.caminhos else [])]:
            for v in range(op.vezes):
                anota(medida="queda", caminho=nome, vez=v, **medir_queda(nome, nova("queda " + nome), v))

    if "gravadores" in op.partes:
        dados = list(ruido(PEQUENO))
        for juntos in (1, 8, 32):
            anota(medida="gravadores", caminho="jepadb", juntos=juntos,
                  trajetorias_s=[medir_gravadores(nova("gravadores"), PEQUENO, dados, juntos) for _ in range(op.vezes)])
        anota(medida="gravadores", caminho="npy com fsync", juntos=1,
              trajetorias_s=[medir_npy_com_fsync(nova("gravadores"), PEQUENO, dados) for _ in range(op.vezes)])
        shutil.rmtree(nova("gravadores"))

    for c in (GRANDE, PEQUENO):
        if c["nome"] not in op.partes:
            continue
        if c is PEQUENO or op.sem_video:
            dados = list(ruido(c))
        else:
            dados = gerar(op, c, nova, anota)
        for nome in op.caminhos:
            pasta = nova(f"{c['nome']} {nome}")
            tempos = []
            for _ in range(op.vezes):
                pasta = nova(f"{c['nome']} {nome}")
                os.sync()
                t = time.perf_counter()
                ARQUIVOS[nome][0](pasta, c, dados)
                if not nome.startswith("jepadb"):  # ele já confirmou cada trajetória no disco
                    no_disco(pasta)
                tempos.append(time.perf_counter() - t)
            tamanho = sum(f.stat().st_blocks * 512 for f in pasta.rglob("*") if f.is_file())
            anota(medida="guardar", dados=c["nome"], caminho=nome, segundos=tempos, bytes=tamanho,
                  vetores=sum(z.nbytes + a.nbytes for z, a in dados))
            caminho = Caminho(nome, pasta, c)
            if nome.startswith("jepadb"):
                t = time.perf_counter()
                caminho.db.settle(60)
                anota(medida="espera do vigia", dados=c["nome"], caminho=nome, segundos=time.perf_counter() - t)
            caminho.conferir(dados)
            for processos in (0, 2):
                for frio in (True, False):
                    taxa = []
                    for v in range(op.vezes):
                        loader = caminho.loader(c["lotes_frio" if frio else "lotes"], 10 + v, processos)
                        (esfriar if frio else esquentar)(pasta)
                        taxa.append(medir(loader) * c["lote"])
                    anota(medida="ler", dados=c["nome"], caminho=nome, processos=processos, frio=frio, janelas_s=taxa)
            caminho.fechar()
            shutil.rmtree(pasta)


def gerar(op, c, nova, anota):
    import video_to_training as exemplo

    exemplo.LADO = IMAGEM
    r = np.random.default_rng(0)
    pasta = nova("grande video")
    acoes = []
    for k in range(c["trajetorias"]):
        quadros, a, _ = exemplo.mundo(r, c["passos"])
        gravar_video(pasta / f"{k:05}.mp4", quadros)
        acoes.append(a)
    encoder = ViT(c["dim"])
    dados, decodificar, codificar = [], [], []
    for k, a in enumerate(acoes):
        t0 = time.perf_counter()
        q = ler_video(pasta / f"{k:05}.mp4", 0, c["passos"])
        t1 = time.perf_counter()
        z = torch.cat([encoder(torch.from_numpy(p)) for p in np.array_split(q, 4)]).numpy()
        decodificar.append(t1 - t0), codificar.append(time.perf_counter() - t1)
        dados.append((z, a))
    anota(medida="gerar", videos=len(dados), passos=c["passos"], decodificar_s=decodificar, encoder_s=codificar,
          video_bytes=sum(f.stat().st_size for f in pasta.iterdir()))
    for processos in (0, 2):
        anota(medida="ler", dados="grande", caminho="video, so decodificar", processos=processos, frio=False,
              janelas_s=[medir(carregador(Video(pasta, c, 30, v), processos)) * c["lote"] for v in range(op.vezes)])
    shutil.rmtree(pasta)
    return dados


def relatar(op):
    linhas = [json.loads(x) for x in open(op.arquivo)]

    def acha(medida, dados, caminho):
        return [x for x in linhas if (x["medida"], x.get("dados"), x.get("caminho")) == (medida, dados, caminho)]

    def faixa(v, casas=0):
        return f"{statistics.median(v):.{casas}f} ({min(v):.{casas}f} a {max(v):.{casas}f})"

    for c in ("grande", "pequeno"):
        print(f"\n## {c}\n\n| Caminho | Guardar, s | Disco, MB | Quente, 0 processos | Quente, 2 | Frio, 0 | Frio, 2 |")
        print("|---|---|---|---|---|---|---|")
        for nome in ("video, so decodificar", *ARQUIVOS):
            ler = {(x["processos"], x["frio"]): faixa(x["janelas_s"]) for x in acha("ler", c, nome)}
            if ler:
                g = acha("guardar", c, nome)
                custo = [faixa(g[0]["segundos"], 2), f"{g[0]['bytes'] / 1e6:.0f}"] if g else ["", ""]
                print("| " + " | ".join([nome, *custo, *(ler.get((p, f), "") for f in (False, True) for p in (0, 2))]) + " |")
    if gerar := next((x for x in linhas if x["medida"] == "gerar"), None):
        a_conta(acha, gerar)
    print("\n## queda\n\n| Caminho | Dadas por gravadas | Lidas certas | Erro |\n|---|---|---|---|")
    for nome in dict.fromkeys(x["caminho"] for x in linhas if x["medida"] == "queda"):
        v = [x for x in linhas if x["medida"] == "queda" and x["caminho"] == nome]
        lista = lambda k: ", ".join(str(x[k]) for x in v)
        print(f"| {nome} | {lista('ditas')} | {lista('certas')} | {next((x['erro'] for x in v if x['erro']), '')} |")
    print()
    for x in linhas:
        if x["medida"] == "gerar":
            d, e, n = sum(x["decodificar_s"]), sum(x["encoder_s"]), x["videos"] * x["passos"]
            print(f"gerar: {n} passos, decodificar {d:.1f} s, encoder {e:.1f} s ({n / e:.0f} por segundo), "
                  f"vídeo {x['video_bytes'] / 1e6:.1f} MB")
        elif x["medida"] == "gravadores":
            print(f"{x['caminho']}, {x['juntos']} ao mesmo tempo: {faixa(x['trajetorias_s'])} trajetórias por segundo")
        elif x["medida"] == "espera do vigia":
            print(f"espera do vigia, {x['dados']}, {x['caminho']}: {x['segundos']:.1f} s")


def a_conta(acha, gerar):
    """Gerar + guardar + ler, em segundos, conforme as passadas. Dados quentes, sem processo a mais."""
    decodificar, encoder = sum(gerar["decodificar_s"]), sum(gerar["encoder_s"])
    janelas = gerar["videos"] * gerar["passos"] // GRANDE["janela"]

    def passada(nome):
        x = next(x for x in acha("ler", "grande", nome) if x["processos"] == 0 and not x["frio"])
        return janelas / statistics.median(x["janelas_s"])

    video = passada("video, so decodificar") + encoder
    print("\n## a conta toda, em segundos\n\n| Caminho | Antes de treinar | Cada passada | 1 | 10 | 100 | Empata com o vídeo em |")
    print("|---|---|---|---|---|---|---|")
    for nome in ("vídeo", *(n for n in ARQUIVOS if acha("ler", "grande", n))):
        antes, cada, empata = 0.0, video, ""
        if nome != "vídeo":
            espera = sum(x["segundos"] for x in acha("espera do vigia", "grande", nome))
            antes = decodificar + encoder + statistics.median(acha("guardar", "grande", nome)[0]["segundos"]) + espera
            cada = passada(nome)
            empata = f"{antes / (video - cada):.2f} passadas"
        print(f"| {nome} | {antes:.1f} | {cada:.2f} | " + " | ".join(f"{antes + n * cada:.0f}" for n in (1, 10, 100)) + f" | {empata} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="ordem", required=True)
    a = s.add_parser("rodar")
    a.add_argument("--pasta", required=True)
    a.add_argument("--saida", required=True)
    a.add_argument("--vezes", type=int, default=3)
    a.add_argument("--partes", nargs="+", default=["queda", "gravadores", "grande", "pequeno"])
    a.add_argument("--caminhos", nargs="+", default=list(ARQUIVOS), choices=list(ARQUIVOS))
    a.add_argument("--sem-video", action="store_true", help="vetores sorteados também nos passos grandes: ninguém comprime, e o "
                   "conteúdo não muda a conta")
    a.add_argument("--ensaio", action="store_true", help="poucos dados, só para ver se roda; os números não valem")
    a = s.add_parser("relatar")
    a.add_argument("arquivo")
    a = s.add_parser("gravar-ate-morrer")
    a.add_argument("nome"), a.add_argument("onde")
    op = p.parse_args()
    if op.ordem == "gravar-ate-morrer":
        gravar_ate_morrer(op.nome, op.onde)
    else:
        {"rodar": rodar, "relatar": relatar}[op.ordem](op)
