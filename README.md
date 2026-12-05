# WALL-E: a recycling sorter that teaches itself

Alloy Robotics × OpenAI Physical AI Hackathon, Sydney, 5 Dec 2026.

WALL-E never learns what metal or plastic is. Items pass under 10 sensors, it groups items that read alike, grades itself with no answer key (variance inside vs between boxes), and gets better every run by evolving 16 "brains". It also works out which sensors only repeat the others and switches them off, so the belt gets shorter and faster.

## What's in here

| Path | What it is |
|---|---|
| `simulation/index.html` | Pitch simulation. Open it in any browser, no install. Step-by-step story of sense, sort, grade, evolve, prune, speed and layout. |
| `sim/walle.py` | Isaac Sim version for the Antioch platform (sense, think, act on a physical belt). |

## Run the browser simulation

Open `simulation/index.html` in a browser (full screen for the pitch). It walks through the story scene by scene, from the problem through to the Antioch results.

Controls: → or Next for the next scene, ← back, click any item to pause and inspect it, R to replay a scene, T for dark/light mode.

## Run on Antioch (Isaac Sim)

`sim/walle.py` drops into the `sim/` folder of the Alloy hackathon starter repo (not included here). From that repo:

```bash
uv run antioch scenario collect
uv run antioch scenario run walle_train --no-stream
```

Scenarios: `walle_train`, `walle_eval_new_seed`, `walle_eval_new_packaging`.

## How it learns

1. **Scan**: each item becomes a row of 10 numbers (0 to 1).
2. **Sort**: each box has a fingerprint; the item goes to the box with the smallest squared distance.
3. **Grade**: score = spread between boxes ÷ spread inside boxes. No labels used.
4. **Evolve**: 16 brains re-sort the run log, the worst 8 are deleted, the best 8 make nudged copies. Step size adapts with the 1/5 rule.
5. **Prune**: a sensor the others already predict (R² ≥ 0.9) gets switched off.

"WALL-E" is a team codename for the hackathon only.
