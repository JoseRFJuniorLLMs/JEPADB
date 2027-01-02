#!/usr/bin/env python3
"""A factory asks: "out of everything the camera saw on this shift, what should I look at?"

    python python/examples/factory.py

A camera watches a conveyor belt. The first shift is normal, and a small model learns from it
what comes next. On the second shift a bottle falls and blocks the belt for 20 seconds. The
model is wrong there, its surprise goes back to the database, and the database then points to
the right seconds of the video, without anyone watching the shift.

The encoder is fixed and random: it stands for yours. The factory is made up. This shows how
to use the database, not that a model is good.
"""

import sys
import tempfile

import numpy as np

import jepadb

GRID, DIM = (2, 6), 16                      # images of 16 x 48, in 12 patches
HZ, SHIFT = 10, 3000                        # 5 minutes, 10 steps per second
FALL = range(1800, 2000)                    # from 3:00 to 3:20 of the second shift
rng = np.random.default_rng(0)
weights = rng.normal(0, 0.3, (64, DIM))


def shift(fall=()):
    """The belt: one bottle every 16 pixels, moving 2 pixels per step."""
    images, belt = [], 0
    for t in range(SHIFT):
        image = np.full((16, 48), 0.2)
        for bottle in range(-16, 64, 16):
            at = bottle + belt % 16
            image[3:14, max(at, 0):max(at + 5, 0)] = 0.9
        if t in fall:                       # the belt stops, and a bottle shakes on its side
            at = 20 + int(rng.integers(0, 4))
            image[9:14, at:at + 12] = 1.0
        else:
            belt += 2
        images.append(image + rng.normal(0, 0.02, image.shape))
    return np.array(images)


def encoder(images):
    return np.tanh((images.reshape(-1, 2, 8, 6, 8).swapaxes(2, 3).reshape(-1, 12, 64) - 0.4) @ weights).astype("float16")


def known(z):
    return np.concatenate([z.reshape(len(z), -1).astype("float64"), np.ones((len(z), 1))], axis=1)


with tempfile.TemporaryDirectory() as temporary, jepadb.connect(sys.argv[1] if sys.argv[1:] else temporary) as db:
    first, second = encoder(shift()), encoder(shift(FALL))
    ep = db.epoch(weights.tobytes(), license="made here", grid=GRID, dim=DIM, dtype="f16", reference=first[:256])

    def record(name, latents):
        with db.record(ep, source="camera-3", key=name, media=f"camera-3/{name}.mp4") as t:
            for i, z in enumerate(latents):
                t.append(z, ts=i * 1_000_000 // HZ)
        return t.trajectory

    # The first shift teaches what is normal
    record("shift-1", first)
    db.settle()
    pairs = [batch.patches for batch in db.replay(ep, window=2, context=1, batch_size=256, batches=8, seed=1)]
    now, after = (np.concatenate([p[:, i] for p in pairs]) for i in (0, 1))
    x, y = known(now), known(after)[:, :-1]
    model = np.linalg.solve(x.T @ x + 1e-2 * np.eye(x.shape[1]), x.T @ y)
    usual = ((x @ model - y) ** 2).sum(axis=1).mean()

    # The second shift: each step is compared with what the model expected
    trajectory = record("shift-2", second)
    steps = db.read(trajectory, ep)
    surprise = np.full(len(steps), np.nan)            # the first step has nothing before it
    surprise[1:] = ((known(steps.patches[:-1]) @ model - known(steps.patches[1:])[:, :-1]) ** 2).sum(axis=1) / usual
    judge = db.bundle(ep, predictor=model.tobytes())
    db.report(steps, surprise=surprise, bundle=judge)
    db.settle()

    print("Surprise in each minute of the second shift (1 is the usual):")
    for minute in range(SHIFT // (60 * HZ)):
        part = surprise[minute * 60 * HZ:][:60 * HZ]
        print(f"  minute {minute + 1}: mean {np.nanmean(part):5.1f}, highest {np.nanmax(part):5.1f}")

    # What to look at, and what to train on: the windows where the model was most wrong
    asked = dict(window=8, context=1, batch_size=64, batches=4, seed=1, media_only=True)
    share = {}
    for policy, who in (("uniform", None), ("surprise_only", judge)):
        batches = list(db.replay(ep, policy=policy, bundle=who, **asked))
        seen = [(t == trajectory and s + 7 >= FALL.start and s < FALL.stop + 1)
                for b in batches for t, s in zip(b.trajectory, b.first_step)]
        share[policy] = np.mean(seen)
        if policy == "surprise_only":                 # the ones it picks far more often than the others
            often = np.concatenate([b.probability for b in batches])
            often = often > 5 * np.median(often)
            clips = np.array([(m, s // HZ) for b in batches for m, s in zip(b.media, b.first_step)], object)[often]

print(f"\nWindows that show the fall: {share['uniform']:.0%} when picked at random, "
      f"{share['surprise_only']:.0%} when picked by surprise.")
video, (start, stop) = clips[0, 0], (clips[:, 1].min(), clips[:, 1].max())
print(f"Watch {video} from {start // 60}:{start % 60:02} to {stop // 60}:{stop % 60:02}.")
assert set(clips[:, 0]) == {"camera-3/shift-2.mp4"} and 178 <= start < 185 and 195 < stop <= 200, clips
assert share["surprise_only"] > 5 * share["uniform"] and np.nanmax(surprise[:FALL.start]) < 5
