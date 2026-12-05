"""WALL-E on Antioch: a self-tuning sorting line in Isaac Sim.

Drop this file into the starter repo's sim/ folder, then:
    uv run antioch scenario collect
    uv run antioch scenario run walle_train --no-stream

Draft written before the event and not yet run on Antioch. Check the API names
against `uv run antioch --help` and the Isaac Sim 6.0.1 docs before relying on it.
"""

import antioch

SENSORS = ["weight", "density", "conductivity", "thermal", "light", "magnetism", "sound", "uv_glow", "bounce", "gloss"]
READ_TIME = [0.4, 0.3, 0.2, 1.5, 0.1, 0.1, 0.2, 0.1, 0.5, 0.15]  # seconds per item, our assumption

# Each material: size (m), mass (kg), restitution, colour, and the signal each sensor gives (0 to 1)
MATERIALS = {
    "aluminium_can": dict(size=(0.066, 0.066, 0.12), mass=0.015, rest=0.55, color=(0.75, 0.78, 0.82),
                          sig=[.15, .90, .90, .86, .82, .02, .60, .06, .55, .78]),
    "steel_can": dict(size=(0.075, 0.075, 0.11), mass=0.05, rest=0.62, color=(0.45, 0.50, 0.55),
                      sig=[.30, .95, .70, .64, .70, .95, .72, .05, .66, .66]),
    "plastic_bottle": dict(size=(0.065, 0.065, 0.2), mass=0.025, rest=0.32, color=(0.3, 0.6, 1.0),
                           sig=[.10, .46, .03, .07, .55, .02, .30, .10, .32, .48]),
    "glass_jar": dict(size=(0.08, 0.08, 0.1), mass=0.2, rest=0.8, color=(0.2, 0.75, 0.5),
                      sig=[.60, .83, .03, .08, .64, .02, .90, .05, .86, .60]),
    "white_paper": dict(size=(0.21, 0.15, 0.01), mass=0.005, rest=0.05, color=(0.95, 0.94, 0.9),
                        sig=[.05, .30, .05, .06, .92, .02, .05, .90, .06, .25]),
    "cardboard": dict(size=(0.15, 0.12, 0.06), mass=0.03, rest=0.1, color=(0.72, 0.52, 0.3),
                      sig=[.12, .25, .05, .06, .34, .02, .10, .08, .11, .28]),
}

BELT_SPEED = 0.6      # m/s along +x
BELT_Y = 0.0
BIN_Y = -0.55         # bins sit beside the belt
FIRST_BIN_X = 2.0
BIN_GAP = 0.45
SPAWN_EVERY = 30      # physics steps between items (0.5 s at 60 Hz)


# ---------- think: the self-improving brain (same maths as the WALL-E page) ----------

class Brain:
    def __init__(self, np, k, d, seed):
        self.np, self.k, self.d = np, k, d
        self.rng = np.random.default_rng(seed)
        self.pop = [self.rng.normal(size=(k, d)) for _ in range(16)]
        self.best = self.pop[0]
        self.sigma = 0.25
        self.mask = np.ones(d, dtype=bool)
        self.best_fit, self.last_improve, self.gen = -1.0, 0, 0
        self.dropped, self.history = [], []
        self.seeded = False

    def assign(self, protos, Z):
        m = self.mask
        dist = ((Z[:, None, m] - protos[None, :, m]) ** 2).sum(-1)
        return dist.argmin(1)

    def score(self, protos, Z):
        np, m = self.np, self.mask
        a = self.assign(protos, Z)
        g = Z[:, m].mean(0)
        within = between = 0.0
        empty = 0
        for j in range(self.k):
            pts = Z[a == j][:, m]
            if len(pts) == 0:
                empty += 1
                continue
            c = pts.mean(0)
            within += ((pts - c) ** 2).sum()
            between += len(pts) * ((c - g) ** 2).sum()
        return between / (within + 1e-6) * (0.6 ** empty)

    def from_samples(self, Z):
        """k-means++ style: start each box at a real item, far from the boxes already placed."""
        np, m = self.np, self.mask
        protos = [Z[self.rng.integers(len(Z))]]
        for _ in range(1, self.k):
            d2 = np.min([((Z[:, m] - p[m]) ** 2).sum(1) for p in protos], axis=0)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            protos.append(Z[self.rng.choice(len(Z), p=p)])
        return np.array(protos, dtype=float) + self.rng.normal(scale=0.01, size=(self.k, self.d))

    def polish(self, protos, Z):
        """One tidy-up step: move each box to the middle of its items; re-home an empty or duplicate box
        onto the item that fits its current box worst (that is usually a second material sharing a box)."""
        np, m = self.np, self.mask
        protos = protos.copy()
        for _ in range(3):
            a = self.assign(protos, Z)
            counts = np.bincount(a, minlength=self.k)
            for j in range(self.k):
                if counts[j]:
                    protos[j] = Z[a == j].mean(0)
            # duplicate boxes: two prototypes almost on top of each other count as one
            for j in range(self.k):
                for i in range(j):
                    if ((protos[i, m] - protos[j, m]) ** 2).sum() < 0.05 * m.sum():
                        counts[j] = 0
            for j in np.where(counts == 0)[0]:
                a = self.assign(protos, Z)
                err = ((Z[:, m] - protos[a][:, m]) ** 2).sum(1)
                protos[j] = Z[int(err.argmax())]
        return protos

    def evolve(self, Z):
        np = self.np
        if not self.seeded and len(Z) >= self.k:  # first look at real items: seed half the population from them
            for i in range(8, 16):
                self.pop[i] = self.from_samples(Z)
            self.seeded = True
        fits = [self.score(p, Z) for p in self.pop]
        order = np.argsort(fits)[::-1]
        survivors = [self.pop[i] for i in order[:8]]
        parent_fit = [fits[i] for i in order[:8]]
        kids = [p + self.rng.normal(scale=self.sigma, size=p.shape) for p in survivors[:5]]
        kids += [self.polish(survivors[0], Z), self.polish(survivors[1], Z)]
        kids.append(self.polish(self.from_samples(Z), Z))  # one newcomer per generation keeps it from getting stuck
        wins = sum(self.score(c, Z) > f for c, f in zip(kids[:5], parent_fit[:5]))
        self.sigma = float(np.clip(self.sigma * (1.15 if wins / 5 > 0.2 else 0.88), 0.03, 0.8))  # loop 2: tunes its own step size
        self.pop = survivors + kids
        fits = [self.score(p, Z) for p in self.pop]
        self.best = self.pop[int(np.argmax(fits))]
        self.gen += 1
        best_fit = max(fits)
        self.history.append(float(best_fit))
        if best_fit > self.best_fit * 1.005:
            self.best_fit, self.last_improve = best_fit, self.gen
        elif self.gen - self.last_improve >= 6 and self.gen >= 12:
            self.prune_or_explore(Z)
        return best_fit

    def prune_or_explore(self, Z):
        """Loop 2 and 3: switch off a sensor the others already predict, or explore when stuck."""
        np = self.np
        self.last_improve = self.gen
        active = [i for i in range(self.d) if self.mask[i]]
        if len(active) > 4:
            for s in sorted(active, key=lambda i: -READ_TIME[i]):
                others = [o for o in active if o != s]
                coef, *_ = np.linalg.lstsq(Z[:, others], Z[:, s], rcond=None)
                resid = Z[:, s] - Z[:, others] @ coef
                r2 = 1 - (resid ** 2).sum() / max((Z[:, s] ** 2).sum(), 1e-9)
                if r2 >= 0.9:
                    self.mask[s] = False
                    self.dropped.append((self.gen, SENSORS[s], round(float(r2), 3)))
                    self.best_fit = -1.0
                    return
        for i in range(12, 16):  # stuck: restart the weakest from fresh real items
            self.pop[i] = self.from_samples(Z)


# ---------- the scenario: sense, think, act in Isaac Sim ----------

def run_walle(run, seed, n_items=160, shift=None):
    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdLux

    rng = np.random.default_rng(seed)
    names = list(MATERIALS)
    k, d = len(names), len(SENSORS)

    world = antioch.world()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(antioch.stage(), "/World/Light").CreateIntensityAttr(1500)
    slick = PhysicsMaterial("/World/Physics/Belt", static_friction=0.05, dynamic_friction=0.05, restitution=0.0)
    belt_len = FIRST_BIN_X + BIN_GAP * k + 0.5
    world.scene.add(FixedCuboid(prim_path="/World/Belt", name="belt", position=np.array([belt_len / 2 - 0.5, BELT_Y, 0.4]),
                                scale=np.array([belt_len, 0.4, 0.04]), color=np.array([0.17, 0.19, 0.22]), physics_material=slick))
    for j in range(k):  # one open bin per box
        x = FIRST_BIN_X + BIN_GAP * j
        for i, (dx, dy, sx, sy) in enumerate([(0, -0.2, 0.4, 0.02), (0, 0.2, 0.4, 0.02), (-0.2, 0, 0.02, 0.4), (0.2, 0, 0.02, 0.4)]):
            world.scene.add(FixedCuboid(prim_path=f"/World/Bin{j}/Wall{i}", name=f"bin{j}_w{i}",
                                        position=np.array([x + dx, BIN_Y + dy, 0.12]), scale=np.array([sx, sy, 0.24]),
                                        color=np.array([0.3, 0.3, 0.3])))
    world.reset()
    set_camera_view(eye=[belt_len / 2, 3.0, 2.2], target=[belt_len / 2, -0.2, 0.3])

    brain = Brain(np, k, d, seed)
    untrained = brain.pop[0].copy()  # the random brain it starts with, kept to show the before/after
    log_x, log_m, items = [], [], []
    mean, sd = np.full(d, 0.5), np.full(d, 0.3)
    purity_hist, landed, pushed = [], 0, 0

    def sense(mat):
        sig = np.array(MATERIALS[mat]["sig"])
        if shift and mat in shift:  # e.g. new packaging arrives mid-run
            sig = np.array(shift[mat])
        return np.clip(sig + rng.normal(scale=0.05, size=d), 0, 1)

    def purity(assign):
        labels = log_m[-len(assign):]
        tot = 0
        for j in range(k):
            ms = [labels[i] for i in range(len(assign)) if assign[i] == j]
            if ms:
                tot += max(ms.count(n) for n in names)
        return tot / max(1, len(assign))

    step, spawned = 0, 0
    while spawned < n_items or any(not it["done"] for it in items):
        run.raise_if_cancelled()
        if spawned < n_items and step % SPAWN_EVERY == 0:
            mat = names[rng.integers(k)]
            spec = MATERIALS[mat]
            mtl = PhysicsMaterial(f"/World/Physics/M{spawned}", static_friction=0.05, dynamic_friction=0.05, restitution=spec["rest"])
            body = world.scene.add(DynamicCuboid(prim_path=f"/World/Item{spawned}", name=f"item{spawned}",
                                                 position=np.array([0.0, BELT_Y, 0.5 + spec["size"][2] / 2]),
                                                 scale=np.array(spec["size"]), mass=spec["mass"],
                                                 color=np.array(spec["color"]), physics_material=mtl))
            items.append(dict(body=body, mat=mat, box=None, pushed=False, done=False))
            spawned += 1

        for it in items:
            if it["done"]:
                continue
            pos = it["body"].get_world_pose()[0]
            vel = it["body"].get_linear_velocity()
            if it["box"] is None and pos[0] > 1.2:  # sense + think at the end of the sensor zone
                x = sense(it["mat"])
                log_x.append(x)
                log_m.append(it["mat"])
                z = (x - mean) / sd
                it["box"] = int(brain.assign(brain.best, z[None])[0])
                if len(log_x) % 4 == 0 and len(log_x) >= 8:  # learn from its own runs
                    X = np.array(log_x[-200:])
                    mean, sd = X.mean(0), np.maximum(X.std(0), 0.02)
                    Z = (X - mean) / sd
                    brain.evolve(Z)
                    purity_hist.append(purity(brain.assign(brain.best, Z)))
            if not it["pushed"]:
                target = FIRST_BIN_X + BIN_GAP * it["box"] if it["box"] is not None else None
                if target is not None and pos[0] >= target:  # act: push off the belt into the box
                    it["body"].set_linear_velocity(np.array([0.0, -1.6, 0.4]))
                    it["pushed"] = True
                    pushed += 1
                else:
                    it["body"].set_linear_velocity(np.array([BELT_SPEED, 0.0, vel[2]]))
            elif pos[2] < 0.3:
                it["done"] = True
                in_bin = abs(pos[1] - BIN_Y) < 0.2 and abs(pos[0] - (FIRST_BIN_X + BIN_GAP * it["box"])) < 0.2
                landed += int(in_bin)
            if pos[0] > belt_len + 1 or pos[2] < -1:
                it["done"] = True
        world.step(render=True)
        step += 1

    active = int(brain.mask.sum())
    Z_all = (np.array(log_x[-200:]) - mean) / sd if log_x else np.zeros((0, d))
    purity_untrained = purity(((Z_all[:, None, :] - untrained[None]) ** 2).sum(-1).argmin(1)) if log_x else 0.0
    belt_m = 0.6 * active + 2.4
    items_per_min = round(60 / (max(READ_TIME[i] for i in range(d) if brain.mask[i]) + 0.25))
    run.add_results({
        "generations": brain.gen,
        "purity_start": purity_hist[0] if purity_hist else 0.0,
        "purity_end": purity_hist[-1] if purity_hist else 0.0,
        "purity_untrained": round(float(purity_untrained), 4),
        "purity_history": [round(float(p), 4) for p in purity_hist],
        "sensors_on_end": active,
        "sensors_dropped": ", ".join(f"{s} (gen {g})" for g, s, _ in brain.dropped) or "none",
        "belt_length_m": belt_m,
        "items_per_min": items_per_min,
        "items_landed_in_a_box": landed / max(1, pushed),
    })
    run.check("learned to sort (90%+ in the right box)", bool(purity_hist) and purity_hist[-1] >= 0.9)
    run.check("found at least one spare sensor", len(brain.dropped) >= 1)
    run.check("items physically land in their box", landed / max(1, pushed) >= 0.85)


@antioch.scenario(tags=["walle", "train"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def walle_train(run: antioch.ScenarioRun) -> None:
    run_walle(run, seed=1)


@antioch.scenario(tags=["walle", "eval"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def walle_eval_new_seed(run: antioch.ScenarioRun) -> None:
    run_walle(run, seed=2)


@antioch.scenario(tags=["walle", "eval"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def walle_eval_new_packaging(run: antioch.ScenarioRun) -> None:
    # Black plastic bottles arrive: near-infrared light reading drops, so WALL-E must retune with no labels
    black_bottle = [.10, .46, .03, .07, .10, .02, .30, .05, .32, .40]
    run_walle(run, seed=3, shift={"plastic_bottle": black_bottle})
