#!/usr/bin/env python3
"""A farmer asks: "which parts of my fields left the expected pattern in the last 3 weeks?"

    python python/examples/farm.py

A drone photographs 6 invented fields once a day, for 120 days. Each field is a grid of 64
plots, and JEPADB keeps one vector per plot and per day, with the water of that day. A small
model learns from those vectors how a plot changes in a week. Where the last 3 weeks went
differently, something happened. No image is opened again to find out.

The encoder is fixed and random: it stands for yours. The fields are made up. This shows how
to use the database, not that a model is good.
"""

import sys
import tempfile

import numpy as np

import jepadb

GRID, DIM = (8, 8), 16                      # 64 plots, 16 numbers for each
DAYS, WEEK, LAST = 120, 7, 21
SICK = (4, 99, {(2, 5), (2, 6), (3, 5), (3, 6)})          # field, first day, plots
rng = np.random.default_rng(0)
weights = rng.normal(0, 1, (36, DIM))


def season(field):
    """Photos of 48 x 48 pixels, one a day, and the water (mm) that came before each one."""
    green = rng.uniform(0.15, 0.25, GRID)
    photos, water = [], np.zeros(DAYS, "float32")
    for day in range(DAYS):
        if day:
            water[day] = rng.choice([0, 0, 5, 20])
            green += 0.004 * water[day] * green * (0.9 - green) - 0.004 * green
            if field == SICK[0] and day >= SICK[1]:
                for plot in SICK[2]:
                    green[plot] *= 0.96
        photos.append(np.kron(green, np.ones((6, 6))) + rng.normal(0, 0.02, (48, 48)))
    return np.array(photos), water


def encoder(photos):
    plots = photos.reshape(-1, 8, 6, 8, 6).swapaxes(2, 3).reshape(-1, 64, 36)
    return np.tanh((plots - 0.5) @ weights / 3).astype("float32")


def known(z, water):
    """What the model sees: each plot today, and the water of the week ahead."""
    week = np.broadcast_to(water[:, None, None], (*z.shape[:2], 1)) / 50
    return np.concatenate([z, week, z * week, np.ones_like(week)], axis=2)


with tempfile.TemporaryDirectory() as temporary, jepadb.connect(sys.argv[1] if sys.argv[1:] else temporary) as db:
    fields = [season(n) for n in range(6)]
    ep = db.epoch(weights.tobytes(), license="made here", grid=GRID, dim=DIM, dtype="f32",
                  reference=encoder(np.concatenate([photos[::3] for photos, _ in fields])))
    recorded = {}
    for n, (photos, water) in enumerate(fields):
        with db.record(ep, source="drone-1", key=f"field-{n}", media=f"field-{n}.zip", without_people=True) as t:
            for day, z in enumerate(encoder(photos)):
                t.append(z, action=water[day:day + 1] if day else None, ts=day * 86_400_000_000)
        recorded[n] = t.trajectory
    db.settle()
    print(f"{len(fields)} fields, {DAYS} days, {64 * len(fields)} plots recorded")

    # Learn how a plot changes in a week, from windows of 8 days that the database picks
    x, y = [], []
    for batch in db.replay(ep, window=WEEK + 1, context=1, batch_size=64, batches=8, seed=1):
        x.append(known(batch.patches[:, 0], batch.actions[:, 1:, 0].sum(axis=1)))
        y.append(batch.patches[:, -1])
    x, y = np.concatenate(x).reshape(-1, 2 * DIM + 2), np.concatenate(y).reshape(-1, DIM)
    model = np.linalg.solve(x.T @ x + 1e-3 * np.eye(x.shape[1]), x.T @ y)
    usual = np.median(((x @ model - y) ** 2).sum(axis=1))

    # The last 3 weeks of each field, plot by plot
    found = {}
    for n, trajectory in recorded.items():
        days = db.read(trajectory, ep, DAYS - LAST - WEEK, DAYS)
        water = np.convolve(days.actions[:, 0], np.ones(WEEK), "valid")[1:]       # of each following week
        guess = known(days.patches[:-WEEK], water) @ model
        surprise = ((guess - days.patches[WEEK:]) ** 2).sum(axis=2).mean(axis=0) / usual
        found[n] = surprise.reshape(GRID)

print("\nHow far each field went from the expected, in its worst plot (1 is the usual):")
for n, plots in found.items():
    print(f"  field {n}: {plots.max():5.1f}")
worst = max(found, key=lambda n: found[n].max())
print(f"\nField {worst}, plot by plot. Go and look where there is a #:")
for row in found[worst]:
    print("  " + " ".join("#" if value > 5 else "." for value in row))

marked = {(n, int(r), int(c)) for n, plots in found.items() for r, c in np.argwhere(plots > 5)}
assert marked == {(SICK[0], *plot) for plot in SICK[2]}, f"the wrong plots were marked: {marked}"
