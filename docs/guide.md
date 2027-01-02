# JEPADB user guide

From an empty folder to a training loop, and then the day-to-day: checking, backing up, erasing, and what each error means. Every command on this page is run by [a test](../python/tests/test_guia.py), in this order and exactly as written.

**Contents:** [Install](#install) · [Five words](#five-words) · [Record](#record) · [When something goes down](#when-something-goes-down) · [Read](#read) · [Train](#train) · [Search](#search) · [Erase](#erase) · [Run it as a service](#run-it-as-a-service) · [Check and back up](#check-and-back-up) · [Errors](#errors) · [Limits](#limits)

## Install

Linux x86-64. Nothing is published yet, so for now it is built from source, which needs Rust and Python 3.10 or newer:

<!-- not run: the test already has the program built -->
```bash
git clone https://github.com/JoseRFJuniorLLMs/JEPADB && cd JEPADB
cargo build --release -p jepa-server
export PATH="$PWD/target/release:$PATH"
pip install ./python          # add [torch] for the PyTorch loader: './python[torch]'
```

## Five words

| Word | What it means |
|---|---|
| **Step** | What the encoder saw at one instant: a grid of vectors, with the action that led to it and the time |
| **Trajectory** | Steps in order, from one recording. It has a `source` (which camera or robot) and a `key` (which recording) |
| **Epoch** | One exact version of the encoder, known by the hash of its weights file. Vectors from two epochs never mix |
| **Window** | A few steps in a row, which is what a predictor trains on |
| **Watchdog** | The part of the server that looks at what arrived and holds back collapsed vectors, those that are all the same |

## Record

This page invents its data, so that you can run it anywhere. `see` stands for your camera and your frozen encoder:

```python
import numpy as np
import jepadb

rng = np.random.default_rng(0)
mix = rng.normal(size=(2, 16 * 32))

def see(state):                              # 16 patches of 32 numbers
    z = np.tanh(state @ mix) + 0.05 * rng.normal(size=16 * 32)
    return z.reshape(16, 32).astype("float16")

def drive(steps, state=(0.0, 0.0)):          # (latent, action that led to it) at each step
    state = np.array(state)
    for i in range(steps):
        action = rng.normal(size=2).astype("float32")
        if i:
            state = 0.9 * state + 0.4 * action
        yield see(state), (action if i else None)
```

Connect to a folder. If no server is running on it, the client starts one and stops it at the end:

```python
db = jepadb.connect("robots/")
```

Register the encoder. `reference` is what it gave for varied scenes, and the database checks that it has not collapsed:

```python
scenes = np.stack([see(rng.normal(size=2)) for _ in range(256)])
ep = db.epoch(b"the bytes of the weights", license="mine",        # or the path: "encoder.pt"
              grid=(4, 4), dim=32, dtype="f16", reference=scenes)
```

Record. When the `with` ends, every step is on disk:

```python
for day in range(4):
    with db.record(ep, source="robot-1", key=f"day-{day}") as t:
        for z, action in drive(300):
            t.append(z, action=action)

print(t.trajectory, t.confirmed)             # the number of the last trajectory, and 300
```

- **`key` goes into the log. Use a code, never a person's name.**
- Steps are encrypted, with one key per trajectory, unless you declare `without_people=True`. That belongs to the source: declare it always the same way.
- `ts` takes the capture time in microseconds. Without it, the client uses the clock.
- `proprio` takes the robot's own state, such as its joints.

## When something goes down

Nothing that was confirmed is lost, and nothing is dropped silently. If the server dies, the client starts it again, or waits for it, and sends again what was not confirmed. If **your** program dies, run it again with `resume=True`. It goes on after the last confirmed step:

```python
robot = list(drive(300))

try:
    with db.record(ep, source="robot-2", key="day-0") as t:
        for i, (z, action) in enumerate(robot):
            t.append(z, action=action)
            if i == 120:
                raise RuntimeError("the program stops here")
except RuntimeError:
    pass

with db.record(ep, source="robot-2", key="day-0", resume=True) as t:
    for z, action in robot[t.next_step:]:    # and goes on from where it was
        t.append(z, action=action)
```

Sending the same steps again is accepted. Different ones in the same place raise `JEPA_E_CONFLICT`. Leaving the `with` without an error closes the recording: after that, nothing can be added to it.

## Read

```python
steps = db.read(t.trajectory, ep, 100, 200)  # steps 100 to 199
assert (steps.patches == np.stack([z for z, _ in robot[100:200]])).all()     # bit for bit
steps.actions, steps.ts, steps.summary       # the summary is the mean of the patches
```

## Train

New steps only enter training and search after the watchdog has looked at them. `settle` waits for that:

```python
db.settle()

for batch in db.replay(ep, window=8, context=4, batch_size=32, batches=10, seed=7):
    z, a = batch.patches, batch.actions      # (32, 8, 16, 32) and (32, 8, 2)
    # predict z[:, 4:] from z[:, :4] and a[:, 4:]
```

- **`actions[:, t]` is the action that led to step `t`.** To go from step 3 to step 4, use `actions[:, 4]`.
- **The same seed gives the same batches**, as long as you pass the same `lsn`, the version of the data. It comes in `batch.meta["lsn"]`:

```python
version = int(batch.meta["lsn"])
with db.record(ep, source="robot-3") as t:   # more data arrives
    for z, action in drive(300):
        t.append(z, action=action)

again = list(db.replay(ep, window=8, context=4, batch_size=32, batches=10, seed=7, lsn=version))
assert (again[-1].patches == batch.patches).all()
```

**To learn while the robot is still moving**, do not wait for the watchdog. It judges a source that keeps recording only every 2,048 steps or so, which is minutes at 10 steps per second. With `include_unjudged=True`, a step can be drawn as soon as it is on disk:

```python
with db.record(ep, source="robot-4") as t:
    for z, action in drive(50):
        t.append(z, action=action)
    t.flush()                                # on disk, and the recording goes on
    fresh = next(db.replay(ep, window=8, batch_size=32, include_unjudged=True))
```

The price is that a broken encoder may reach your model before the watchdog rejects those steps. From then on they are left out, even in the middle of a run.

With PyTorch, `jepadb.torch.Replay` delivers tensors and runs in several workers: see [the client's page](../python/README.md#train).

**Sampling is uniform by default, and that is what we recommend.** In our [experiment](../experimentos/valor/RESULTADO.md), choosing windows by the model's error did not train a better one.

## Search

Given a scene, find the most similar ones and what came after each:

```python
scene = robot[50][0].mean(axis=0)            # the summary of one step, (32,)
hits = db.search(ep, scene, k=5, horizon=8)
hits.distance, hits.summary, hits.actions    # from the nearest to the farthest
```

`hits.steps[i]` says how many of the steps in row `i` exist: a recording may end before the horizon. **It keeps one scene in every 16 steps**, 1.6 seconds at 10 steps per second, and compares them all: something shorter than that may not be found. Like training, it only brings what the watchdog has seen, so call `settle` after recording.

Three short programs put all of this together, each with a question to answer: [a car](../python/examples/car.py) that remembers a pedestrian, [a farm](../python/examples/farm.py) that finds the sick plots, and [a factory](../python/examples/factory.py) that points to the seconds worth watching.

## Erase

Which training runs had this recording, and in which batches? Ask by name before erasing it, or by its number at any time, also after:

```python
db.trained_on(source="robot-1", key="day-2")             # {run: [(first, one past the last), ...]}
db.erase(source="robot-1", key="day-2", person="Ana")    # there is no undo
```

`run` is the one in `batch.meta["run"]`. The server takes note of up to 64 batches at a time, so the recording is in some batch of each range, and in none outside them.

When it returns, no read, search or batch brings that trajectory, and the key that opened it is destroyed. Batches already on their way to the trainer may still hold it. **Copies of the folder that you made before still have the key**, and the original video is not in the database: erase those yourself.

```python
db.close()
```

## Run it as a service

With the database closed, the same folder can be served on its own, for several programs at once:

<!-- not run: it stays up until you stop it -->
```bash
jepadb serve robots/ --listen 127.0.0.1:7432
```

Programs on the same machine keep using `jepadb.connect("robots/")`: the address and the access token are in that folder, and only the user who runs the server can read the token.

From another machine, a certificate is required. Without one, the server refuses to start outside `127.0.0.1`:

<!-- not run: it needs your certificate -->
```bash
jepadb serve robots/ --listen 0.0.0.0:7432 --tls-cert cert.pem --tls-key key.pem
```

<!-- not run: it needs that server -->
```python
db = jepadb.connect("grpc+tls://robots.example.com:7432", token="what is in robots/token")
```

**To keep the folder useless to whoever copies it**, encrypt its keys with a master key kept somewhere else. Decide before recording, and keep a copy of it: without the master key, nothing encrypted can be read.

```bash
head -c 32 /dev/urandom > master.key && chmod 600 master.key
jepadb init safe/ --master-key master.key
```

Use the same option in every command on that folder. The Python client does not take it, so start the server yourself.

## Check and back up

```bash
jepadb status robots/          # what is in it
jepadb verify robots/          # reads everything and compares; changes nothing
jepadb backup robots/ copy/    # a whole database in a new folder, while it records
jepadb verify copy/
```

`verify` exits with 0 when everything is right, 1 when it found damage, and 2 when it could not check. It also works with the server running, and so does `status`.

`backup` works with the server running, which goes on recording, or stopped, and then it changes nothing in the original folder. The copy holds everything confirmed when it started, and usually more. **To restore, open the copy**: `jepadb serve copy/`, or move it to where the original was.

- A copy that was interrupted refuses to open. Run the same command again.
- It exits with 1 if it found blocks that were already damaged. They go as they are, and the answer lists them.
- The copy has the keys inside. Without a master key, whoever gets the copy reads everything.
- **What you erase later stays in older copies.** Erase it there too, or make new ones.
- Do not use `cp` while the server runs: it may mix two moments.

## Errors

Errors are `jepadb.JepaError`. Compare `error.code`, never the text, which may change and is in Portuguese for now.

| Code | What happened | What to do |
|---|---|---|
| `JEPA_E_BUSY` | The queue is full | Nothing: the client waits and sends again |
| `JEPA_E_UNREACHABLE` | No server answered | Start it, or look at `server.log` in the folder |
| `JEPA_E_CONFLICT` | Different data for something that already exists | Use another `key`, or `resume=True` to go on |
| `JEPA_E_INVALID` | The request is wrong | Read the text: repeating will not help |
| `JEPA_E_NON_FINITE` | NaN or infinity in the vectors | Look at your encoder |
| `JEPA_E_SPACE_MISMATCH` | Vectors from different encoders together | Use the epoch of the encoder that made them |
| `JEPA_E_FENCED` | Another program took over this trajectory | Only one may write; stop the older one |
| `JEPA_E_NOT_FOUND` | It does not exist | Check the number, the source or the key |
| `JEPA_E_SHREDDED` | It was erased on purpose | There is no way back |
| `JEPA_E_KEY_MISSING` | The key is gone, and nobody asked to erase it | Bring the folder back from a backup |
| `JEPA_E_DISK_FULL` | The disk is full | Free some space: writing works again by itself |
| `JEPA_E_READ_ONLY` | The disk failed while writing | Reading still works. Check the disk, then restart the server |
| `JEPA_E_CORRUPT` | What is on disk is not what was written | Run `jepadb verify`, and bring back a backup |
| `JEPA_E_LOCKED` | Another server has this folder open | Connect to that one, or stop it |
| `JEPA_E_STALE` | The version of the data asked for is not there | Ask again without `lsn` |
| `JEPA_E_TOO_LARGE` | Past a limit | The text says which one |
| `JEPA_E_IO` | The system refused to read or write | Look at the text: permission, or a disk that went away |
| `JEPA_E_FORMAT` | The folder was written by another version | Open it with the version that made it |
| `JEPA_E_UNSUPPORTED` | This version does not do that | Update the server or the client |
| `JEPA_E_RECON_MISMATCH` | A step did not come back as it was recorded | Run `jepadb verify`, and tell us |

```python
db = jepadb.connect("robots/")
try:
    db.read(999, ep)
except jepadb.JepaError as error:
    print(error.code)                        # JEPA_E_NOT_FOUND
db.close()
```

## Limits

- **One server, one machine.** No replicas and no cluster.
- **One password, with access to everything.** No users or permissions yet.
- **Linux only**, and the GPU is never used by the database itself.
- **The file format may still change**, with no automatic migration: keep the original data.
- **For a finished dataset that nobody is still writing, plain files are faster to read.** We [measured it](../experimentos/arquivos/RESULTADO.md).
- A source that stopped with fewer steps than the vector has dimensions is never released by the watchdog, and `settle` says so. Give short recordings of the same camera the same `source`.
- At most 65,536 steps per read and 64 calls at the same time.
