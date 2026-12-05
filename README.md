# WALL-E: a recycling sorter that teaches itself

Alloy Robotics × OpenAI Physical AI Hackathon, Sydney, 5 Dec 2026.

WALL-E never learns what metal or plastic is. Items pass under 10 sensors, it groups items that read alike, grades itself with no answer key (variance inside vs between boxes), and gets better every run by evolving 16 "brains". It also works out which sensors only repeat the others and switches them off, so the belt gets shorter and faster.

## What's in here

| Path | What it is |
|---|---|
| `simulation/index.html` | Browser simulation. Open it in any browser, no install. Live belt, the sort maths, variance grading, evolution and sensor pruning. |
| `sim/walle.py` | Isaac Sim version for the Antioch platform (sense, think, act on a physical belt). |

## Run the browser simulation

Open `simulation/index.html` in a browser. Press **Fast-forward** to jump 60 generations, or **Step one item** and click an item to see its distance sum.

Typical run: about 52% of items in the right box at the start, past 99% by the end, with thermal, bounce and gloss switched off (10 sensors down to 7).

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
