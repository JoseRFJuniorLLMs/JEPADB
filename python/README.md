# JEPADB for Python

Record trajectories of latents, get training windows back, and tell the database what the training measured. Pure Python over `pyarrow` and `numpy`; PyTorch is optional. Licensed under [Apache 2.0](LICENSE).

> **Under construction**, like the rest of [JEPADB](../README.md). Nothing is on PyPI, and the interface may still change.

```bash
cargo build --release -p jepa-server && export JEPADB_BIN=$PWD/target/release/jepadb
pip install './python[torch]'          # or ./python, without PyTorch
```

New here? The [user guide](../docs/guide.md) goes step by step, and covers running, backing up, erasing and every error.

## The whole path, in one command

```bash
python python/examples/video_to_training.py
```

It invents videos of an agent pushing a ball, trains a small I-JEPA encoder on the frames and freezes it, records what the encoder saw, kills the server with `kill -9` halfway through, goes on, checks that everything reads back bit for bit, and trains a predictor with the windows and weights the database delivers. About a minute and a half on a 4-core CPU, with no data or model from anyone else. The world is small and made up: it shows that the pieces fit, not that a model is good.

## Record

```python
import jepadb

db = jepadb.connect("data/")    # starts the server of that folder if it is not running

ep = db.epoch("encoder.pt", license="MIT", grid=(16, 16), dim=1024, dtype="f16",
              reference=encoder(varied_scenes))    # (scenes, 256, 1024)

with db.record(ep, source="cam04", media="cam04.mp4") as t:
    for z, a, ts in camera:     # z: (256, 1024)
        t.append(z, action=a, ts=ts)
# Out of the `with`, every step is on the server's disk.
```

- **The epoch is the content of the weights file**, never its name. New weights, new epoch, and the two never mix.
- **A new epoch must be approved before it receives data.** `reference` holds the vectors the encoder gave for a fixed, varied set of scenes, and the database checks that it has not collapsed. Without one, a person vouches for it: `db.approve(ep, person=..., why=...)`.
- **`action` is the one that led to this step.** Step 0 has none.
- **Recording the same thing again is safe.** Equal steps are accepted, different ones raise `JEPA_E_CONFLICT`. `resume=True` continues after the last confirmed step.
- **When the database is full, goes down or restarts, the client waits and sends again.** `t.waited` says for how long. It gives up with an error after `timeout` seconds without progress, and never drops a step silently. `t.confirmed` says up to where the steps are on disk, and `t.flush()` waits for all of them.
- **Data is encrypted** unless you state `without_people=True`, and so are the trajectory's `key` and media address. Erasing a trajectory destroys its key, and the three go with it. The name of the `source` stays in the clear: do not put a person in it.
- **Importing many short trajectories? Record several at once**, in threads: closing one waits for the disk, and 8 at a time went 4 times faster than one by one.
- **Short clips are fine, one per source or not.** The watchdog judges them together, never mixed with data it has already approved. Only in a database with nothing approved yet do they wait, until they add up to as many varied steps as the vector has dimensions (1,024 for `dim=1024`), not counting steps nearly equal to the one before. `db.status()["watchdog"]["waiting"]` says which sources wait, why, and how many steps are missing.

## Train

```python
from jepadb.torch import Replay

if __name__ == "__main__":      # needed with num_workers > 0
    db.settle()                 # new steps only count after the collapse watchdog has seen them
    data = Replay(db, ep, window=16, context=8, batch_size=32, batches=1000, seed=7)
    for batch in data.loader(num_workers=2, pin_memory=True):
        z, a = batch.patches.float(), batch.actions
        error = per_window_error(model(z[:, :-1], a[:, 1:]), z[:, 1:])   # (32,)
        (error * batch.weight).mean().backward()
```

- **The same seed gives the same batches** for the same `lsn`, the version of the data: with any number of workers, after recording more, and after a restart. Keep `data.lsn` to repeat a training run. `data.refresh()` moves to what is in the database now.
- **Training while you record?** `include_unjudged=True` also draws the steps the watchdog has not judged yet, instead of waiting minutes for it. What it rejects later leaves the batches from then on.
- **The default sampling is uniform.** In our [value experiment](../experimentos/valor/RESULTADO.md), choosing by error did not train better.
- Without PyTorch, `db.replay(ep, window=16, context=8, batch_size=32, seed=7)` yields the same batches in `numpy`. BF16 arrives as raw bits (`uint16`); `jepadb.from_bf16` converts it. In PyTorch it is already `bfloat16`.

**Experimental:** the trainer can return what it measured, and the next batches favor the windows where the model was wrong and unsure. `weight` then corrects the sampling bias; leave it out, and the model learns that the world is made of whatever was sampled more.

```python
db.report(batch, surprise=error, uncertainty=spread)      # one per window, or one per step
data.refresh(policy="jepadb")
```

## Against plain files

We [measured it](../experimentos/arquivos/RESULTADO.md) on a 4-core CPU, with the same vectors, windows and precision. For a finished dataset that nobody is still writing, **files win**: memory-mapped `.npy` delivered 2,032 windows per second and JEPADB 315 (197 kB steps, warm cache), and JEPADB was the slowest to write. Every way of storing vectors beat decoding video and running the encoder again on each pass; JEPADB paid for itself on the second one. 

We also [measured](../experimentos/ao_vivo/RESULTADO.md) what files do not do by themselves, against a careful 78-line script. Recording while training: the script won again, and a new step could be sampled after 0.1 s, against 16 s in JEPADB, which waits for the collapse watchdog. Erasing during training and switching encoders: a tie on the result. The script gets there only if its author remembers each case, and nothing warns when one is forgotten.

## Read and search

```python
steps = db.read(t.trajectory, ep, 100, 200)   # steps.patches, steps.actions, steps.ts, ...

hits = db.search(ep, scene, k=5, horizon=16)  # the most similar states, and what came after each one
hits.distance, hits.summary, hits.actions, hits.steps
```

`scene` is one summary vector from the same encoder. By default the search brings summaries and actions; `patches=True` brings the whole grid, and costs more.

## Erase

```python
db.erase(source="cam04", key="2026-12-30", person="Ana")   # for good: there is no undo
```

When it returns, no read or search brings that trajectory, the server puts it in no more batches, and the key that opened it is gone. Batches already on their way to the trainer may still hold it, and a trajectory recorded with `without_people=True` stays in the disk file until half of that file is dead: `clear_bytes_left` in the answer says how much.

## Tests

```bash
pip install './python[test,torch]'
cargo build -p jepa-server      # without it, only the tests against the stand-in server run
python -m pytest python -k "not exemplo" &   # the two halves take about 25 s each,
python -m pytest python -k exemplo; wait      # and can run at the same time
JEPA_MODELO=50 python -m pytest python/tests/test_modelo.py   # random use, with kill -9, against a model
JEPA_JUNTOS=60 python -m pytest python/tests/test_ao_mesmo_tempo.py   # ten clients at once, with kill -9
```
