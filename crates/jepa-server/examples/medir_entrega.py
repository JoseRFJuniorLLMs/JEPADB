"""A mesma entrega do `medir_entrega.rs`, recebida pelo `pyarrow`.

    python medir_entrega.py target/release/examples/medir_entrega /pasta/no/disco claro|cifrado [lotes|read|search]

`lotes` é o replay. `read` lê as 12 trajetórias inteiras, e `search` faz 12 buscas
de 10 achados com os 16 passos seguintes, sempre com os *patches*.
"""

import json
import random
import subprocess
import sys
import time

import pyarrow.flight as fl

WINDOWS, BATCHES, MB = 8, 12, 8 * 16 * 512 * 1024 / 1e6


def drop_cache():
    with open("/proc/sys/vm/drop_caches", "w") as f:
        f.write("3")


def deliver(client, options, epoch, seed, cold):
    if cold:
        drop_cache()
    t = time.perf_counter()
    order = {"v": 1, "op": "replay", "epoch": epoch, "window": 16, "context": 2, "batch_size": WINDOWS,
             "seed": seed, "batches": BATCHES}
    rows = sum(c.data.num_rows for c in client.do_get(fl.Ticket(json.dumps(order)), options))
    assert rows == WINDOWS * BATCHES
    return time.perf_counter() - t


def ask(client, options, epoch, op, cold):
    """MB/s de 12 pedidos seguidos."""
    if cold:
        drop_cache()
    order = {"v": 1, "op": op, "epoch": epoch, "patches": True}
    t, rows = time.perf_counter(), 0
    for k in range(1, 13):
        order |= ({"trajectory": k, "from": 0} if op == "read" else
                  {"weights_sha256": "a" * 64, "k": 10, "vector": [random.gauss(0, 1) for _ in range(1024)]})
        rows += sum(c.data.num_rows for c in client.do_get(fl.Ticket(json.dumps(order)), options))
    return rows * (1 if op == "read" else 17) * 0.524288 / (time.perf_counter() - t)


def main():
    program, folder, kind = sys.argv[1:4]
    what = sys.argv[4] if len(sys.argv) > 4 else "lotes"
    server = subprocess.Popen([program, folder, "servir", kind], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    line = next(x for x in server.stdout if x.startswith("http"))
    url, token, epoch = line.split()
    client = fl.connect(url.replace("http", "grpc"), generic_options=[("grpc.max_receive_message_length", -1)])
    options = fl.FlightCallOptions(headers=[(b"authorization", f"Bearer {token}".encode())])
    for cold in (True, False) if what != "lotes" else ():
        all = sorted(ask(client, options, int(epoch), what, cold) for _ in range(3))
        print(f"   {kind:<8} cache {'solto ' if cold else 'quente'} {what:<6} {all[1]:6.0f} MB/s   (pior {all[0]:.0f})", flush=True)
    for cold in (True, False) if what == "lotes" else ():
        all = sorted(deliver(client, options, int(epoch), seed, cold) for seed in range(2, 9))
        ms = all[len(all) // 2] * 1e3 / BATCHES
        print(f"   {kind:<8} cache {'solto ' if cold else 'quente'} {ms:7.1f} ms por lote {MB / ms * 1e3:6.0f} MB/s"
              f"   (pior {MB * BATCHES / all[-1]:.0f})", flush=True)
    client.close()
    server.communicate("fim\n")


main()
