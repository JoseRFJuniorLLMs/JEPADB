#!/usr/bin/env python3
"""A car asks its memory: "have I seen a scene like this, and what did the driver do next?"

    python python/examples/car.py

It invents 30 drives, half of them with a pedestrian who crosses the road, and records what
an encoder saw at each instant, with the steering and the brake. Then comes a new drive. At
the moment a pedestrian shows up, it searches for similar scenes and reads what the driver
did in the second after each one.

The encoder is fixed and random: it stands for yours. The world is made up. This shows how
to use the database, not that a model is good.
"""

import sys
import tempfile

import numpy as np

import jepadb

GRID, DIM = (4, 4), 32                      # the image, 24 x 32, in 16 patches
TRIP, HZ = 80, 10                           # 8 seconds, 10 steps per second
rng = np.random.default_rng(0)


def drive(crossing):
    """One drive: the images, the actions that led to each one, and when somebody is on the road."""
    lane, light = rng.normal(0, 1), rng.uniform(0.8, 1.2)
    start = rng.integers(20, 40) if crossing else TRIP
    speed, far, images, actions, people = 1.0, 1.0, [], [], []
    action = np.zeros(2, "float32")
    for t in range(TRIP):
        person = start <= t < start + 30
        image = np.full((24, 32), 0.3)
        for line in (6, 25):
            image[:, int(np.clip(line - lane, 0, 31))] = 0.9
        if person:
            far = max(0.2, far - 0.05 * speed)
            top, side = int(14 - 10 * far), 1 + (t - start) * 9 // 10
            image[top:top + 10, side:side + 5] = 1.0
        images.append(light * image + rng.normal(0, 0.02, image.shape))
        actions.append(action)
        people.append(person)
        # What the driver does now leads to the next step
        brake = 0.8 + rng.normal(0, 0.05) if person else 0.0
        action = np.array([-0.3 * lane + rng.normal(0, 0.1), brake], "float32")
        lane += action[0]
        speed = np.clip(speed + 0.1 - 0.4 * brake, 0, 1)
    return np.array(images), np.array(actions), np.array(people)


def patches(images):
    even = images / images.mean((1, 2), keepdims=True)      # the light of the day does not matter
    return even.reshape(-1, 4, 6, 4, 8).swapaxes(2, 3).reshape(-1, 16, 48)


average = patches(np.concatenate([drive(crossing=False)[0] for _ in range(4)])).mean(0)
weights = rng.normal(0, 0.3, (48, DIM))


def encoder(images):
    return np.tanh((patches(images) - average) @ weights).astype("float16")


with tempfile.TemporaryDirectory() as temporary, jepadb.connect(sys.argv[1] if sys.argv[1:] else temporary) as db:
    scenes = np.concatenate([encoder(drive(n % 2)[0]) for n in range(8)])
    ep = db.epoch(weights.tobytes(), license="made here", grid=GRID, dim=DIM, dtype="f16", reference=scenes)

    happened = {}
    for n in range(30):
        images, actions, people = drive(crossing=n % 2)
        with db.record(ep, source="car-1", key=f"trip-{n}", media=f"car-1/trip-{n}.mp4") as t:
            for i, z in enumerate(encoder(images)):
                t.append(z, action=actions[i] if i else None, ts=i * 1_000_000 // HZ)
        happened[t.trajectory] = (n, people)
    db.settle()                                       # only what the watchdog has seen can be found
    print(f"{len(happened)} drives recorded: {db.status()['steps']} steps")

    def remember(title, z):
        """The 5 most similar scenes, and how hard the driver braked in the following second."""
        hits = db.search(ep, z.mean(axis=0), k=5, horizon=HZ)
        braked = hits.actions[:, 1:, 1].mean(axis=1)
        print(f"\n{title}")
        for i, trajectory in enumerate(hits.trajectory):
            n, _ = happened[int(trajectory)]
            print(f"  like trip {n:2} at {hits.ts[i, 0] / 1e6:3.1f} s: brake {braked[i]:.2f} in the next second")
        return braked.mean()

    images, _, people = drive(crossing=True)          # a new drive, not recorded
    now = int(np.argmax(people)) + 3                  # a pedestrian has just stepped in
    z = encoder(images)
    quiet, crossing = remember("The road is clear:", z[5]), remember("Someone is crossing:", z[now])

print(f"\nThe memory says: brake {quiet:.2f} on a clear road, {crossing:.2f} when someone is crossing.")
assert crossing > 0.4 > 0.2 > quiet, "the search did not find the right moments"
