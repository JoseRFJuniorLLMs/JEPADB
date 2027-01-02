# JEPADB for Linux x86-64

The database for JEPA latents and trajectories, already compiled. Nothing here needs Rust or a compiler.

> **First version.** The file format and the interface may still change, and there is no automatic migration yet: keep the original data. What was measured, and what was not, is in the [release notes](https://github.com/JoseRFJuniorLLMs/JEPADB/blob/main/docs/lancamentos/0.1.0.md).

## With Python

```bash
pip install ./jepadb-0.1.0-py3-none-any.whl ./jepadb_server-0.1.0-*.whl
```

```python
import numpy as np, jepadb

with jepadb.connect("my-data/") as db:     # creates the folder and starts the server by itself
    ep = db.epoch(b"my encoder weights", license="mine", grid=(4, 4), dim=16, dtype="f32")
    db.approve(ep, person="me", why="trying it out")
    with db.record(ep, source="robot-1") as t:
        for i in range(200):
            t.append(np.random.randn(16, 16).astype("float32"), action=None if i == 0 else [0.1, 0.2])
    db.settle()                            # the collapse watchdog looks at what arrived
    batch = next(iter(db.replay(ep, window=2, batch_size=8)))
    print(batch.patches.shape, batch.actions.shape)
```

The [user guide](https://github.com/JoseRFJuniorLLMs/JEPADB/blob/main/docs/guide.md) goes from here to a training loop, and explains every error.

## Without Python

```bash
tar xzf jepadb-0.1.0-linux-x86_64.tar.gz && cd jepadb-0.1.0-linux-x86_64
./jepadb serve my-data/        # creates the database; the access token is in my-data/token
./jepadb verify my-data/       # checks the log, the catalog, every block and every key
./jepadb --help
```

Any Arrow Flight client can talk to it: the orders are in [SPEC-009](https://github.com/JoseRFJuniorLLMs/JEPADB/blob/main/docs/specs/09-api-e-integracao-ml.md) (in Portuguese).

## What is inside

| File | What it is |
|---|---|
| `jepadb` | The server and the command line. Needs Linux x86-64 and glibc 2.31 or newer: Debian 11, Ubuntu 20.04, RHEL 9 and later |
| `sbom.cdx.json` | Every component compiled into it, in CycloneDX |
| `THIRD-PARTY-LICENSES.txt` | The licenses of those components |
| `SOURCE.txt` | The exact commit it was compiled from, and where the source code is |
| `LICENSE`, `GPL-EXCEPTION.md` | GPL-2.0-only, with an exception for Apache 2.0 libraries. The Python client is Apache 2.0 |

`sha256sum -c SHA256SUMS` checks the download.
