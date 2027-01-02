#!/usr/bin/env python3
"""Mede o `jepadb serve` pela rede, com um cliente Flight sem código do JEPADB.

    cargo build --release -p jepa-server
    python3 medir.py PASTA_VAZIA [--robos 20] [--hz 10] [--segundos 60]

1. Robôs gravando ao mesmo tempo, um passo por vez: quanto cada um espera do envio do passo
   até a resposta de que ele está no disco (a meta "Confirmação, p99" da SPEC-010).
2. Um robô só, o mais depressa que dá.
3. Entrega de lotes de treino, com os blocos já na memória do sistema.

Precisa de numpy e pyarrow. A PASTA precisa de uns 10 GB, e fica lá no fim.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.flight as fl

RAIZ = Path(__file__).resolve().parents[2]
PATCHES, DIM, BLOCO = 256, 1024, 16           # o passo de referência: 512 KiB em f16
PESOS = hashlib.sha256(b"nenhum modelo: numeros sorteados").hexdigest()


class Banco:
    def __init__(self, pasta):
        self.p = subprocess.Popen([RAIZ / "target/release/jepadb", "serve", pasta, "--listen", "127.0.0.1:0"],
                                  stdout=subprocess.DEVNULL)
        while not (pasta / "endpoint").exists():
            time.sleep(0.05)
        self.url = (pasta / "endpoint").read_text().strip()
        senha = b"Bearer " + (pasta / "token").read_bytes().strip()
        self.op = fl.FlightCallOptions(headers=[(b"authorization", senha)])
        self.c = fl.connect(self.url)
        self.epoca = self.acao("register_epoch", name="medida", dim=DIM, grid=[16, 16], dtype="f16",
                               preprocess_sha256="0" * 64,
                               context_encoder={"weights_sha256": PESOS, "license": "nossa"})["epoch"]
        self.acao("approve_epoch", epoch=self.epoca, person="medida", why="medida")

    def acao(self, nome, **o):
        r = self.c.do_action(fl.Action(nome, json.dumps({"v": 1, **o}).encode()), self.op)
        return json.loads(next(iter(r)).body.to_pybytes())

    def gravar(self, c, fonte):
        t = self.acao("open_trajectory", source=fonte, key=fonte, without_people=True)
        d = fl.FlightDescriptor.for_command(json.dumps({
            "v": 1, "op": "append", "epoch": self.epoca, "trajectory": t["trajectory"],
            "writer_token": t["writer_token"], "weights_sha256": PESOS}))
        w, r = c.do_put(d, passos(0, 1).schema, self.op)
        return t["trajectory"], w, r


SORTEIO = np.random.default_rng(1).standard_normal((64, PATCHES * DIM), dtype=np.float32).astype(np.float16)


def passos(i, n):
    """Números sorteados, que nenhum disco comprime."""
    fixa = lambda x: pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), x.shape[1])
    return pa.record_batch({
        "step_index": pa.array(np.arange(i, i + n, dtype=np.uint32)),
        "ts_capture_us": pa.array(np.arange(i, i + n, dtype=np.int64) * 100_000),
        "patches": fixa(SORTEIO[(i + np.arange(n)) % 64]), "action_in": fixa(np.full((n, 7), i, np.float32))})


def confirmacoes(r):
    while (m := r.read()) is not None:
        yield json.loads(m.to_pybytes())["next_step"]


def robo(banco, n, hz, segundos, largada, esperas, atrasos):
    c = fl.connect(banco.url)
    _, w, r = banco.gravar(c, f"robo{n}")
    total = int(hz * segundos)
    enviado, feito = np.zeros(total), np.zeros(total)

    def ouvir():
        ate = 0
        for proximo in confirmacoes(r):
            feito[ate:proximo], ate = time.perf_counter(), proximo

    ouvinte = threading.Thread(target=ouvir)
    ouvinte.start()
    largada.wait()
    t0 = time.perf_counter() + n / hz / 20     # os robôs não batem todos no mesmo instante
    for i in range(total):
        quando = t0 + i / hz
        time.sleep(max(0.0, quando - time.perf_counter()))
        enviado[i] = time.perf_counter()
        atrasos.append(enviado[i] - quando)
        w.write_batch(passos(i, 1))
    w.done_writing()
    ouvinte.join()
    w.close()
    if (feito == 0).any():
        raise SystemExit(f"robô {n}: passo sem confirmação")
    esperas.append(feito - enviado)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pasta", type=Path)
    p.add_argument("--robos", type=int, default=20)
    p.add_argument("--hz", type=float, default=10)
    p.add_argument("--segundos", type=float, default=60)
    a = p.parse_args()
    a.pasta.mkdir(parents=True, exist_ok=True)
    if any(a.pasta.iterdir()):
        raise SystemExit(f"{a.pasta} não está vazia")
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    commit = subprocess.run(["git", "-C", RAIZ, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, commit {commit}, {cpu}, {os.cpu_count()} núcleos, "
          f"{platform.platform()}, pyarrow {pa.__version__}; carga da máquina antes: {os.getloadavg()[0]:.2f}")
    b = Banco(a.pasta)
    try:
        mb = PATCHES * DIM * 2 / 1e6
        largada, esperas, atrasos = threading.Barrier(a.robos), [], []
        ts = [threading.Thread(target=robo, args=(b, n, a.hz, a.segundos, largada, esperas, atrasos)) for n in range(a.robos)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if len(esperas) != a.robos:
            raise SystemExit("um robô parou no meio")
        e = np.sort(np.concatenate(esperas)) * 1000
        q = lambda f: e[min(int(f * len(e)), len(e) - 1)]
        print(f"1. {a.robos} robôs a {a.hz:g} Hz por {a.segundos:g} s, {a.robos * a.hz * mb:.0f} MB/s, {len(e)} passos de 512 KiB: "
              f"confirmação em {q(.5):.0f} ms na mediana, {q(.99):.0f} ms no p99, {e[-1]:.0f} ms na pior; "
              f"o cliente saiu até {max(atrasos) * 1000:.0f} ms atrasado")

        n, t0 = 2048, time.perf_counter()
        traj, w, r = b.gravar(b.c, "sozinho")
        for i in range(0, n, BLOCO):
            w.write_batch(passos(i, BLOCO))
        w.done_writing()
        assert list(confirmacoes(r))[-1] == n
        dt = time.perf_counter() - t0
        w.close()
        print(f"2. um robô sem pausa: {n} passos em {dt:.2f} s, {n * mb / dt:.0f} MB/s, até estar tudo no disco")

        b.acao("set_health", epoch=b.epoca, trajectory=traj, **{"from": 0, "to": n}, health="healthy", person="medida", why="medida")
        for rodada in ("primeira", "segunda"):
            t0, linhas, lidos, lotes = time.perf_counter(), 0, 0, 60
            o = {"v": 1, "op": "replay", "epoch": b.epoca, "window": 8, "context": 4, "batch_size": 16, "seed": 7, "batches": lotes}
            for pedaco in b.c.do_get(fl.Ticket(json.dumps(o).encode()), b.op):
                x = pedaco.data["patches"].values.to_numpy(zero_copy_only=True)
                lidos, linhas = lidos + x.nbytes, linhas + pedaco.data.num_rows
            dt = time.perf_counter() - t0
            assert linhas == lotes * 16
            print(f"3. replay, {rodada} vez: {lotes} lotes de 16 janelas de 8 passos, {lidos / 1e6 / dt:.0f} MB/s, {lotes / dt:.1f} lotes/s")
        v = b.acao("verify")
        print(f"verify: {'certo' if v['ok'] else 'DEFEITO'}, {v['steps']} passos")
    finally:
        b.p.terminate()
        b.p.wait()


if __name__ == "__main__":
    main()
