# VPD memorization experiments

Experiments running VPD (param-decomp) on trained `SimpleModel` memorizers, on Modal.

## Contents

- `model.py` — the `SimpleModel` definition.
- `train.py` — trains memorizer checkpoints on Modal, logging to wandb.
- `decompose*.py` — run VPD on a checkpoint on Modal (variants: concatenated params, hand-made initialization).
- `visualize*.py` — plots of the resulting decompositions.
- `test_handmade.py` — tests for the hand-made decomposition.
- `checkpoints/` — trained model checkpoints (`.pt`).
- `decomposition/` — VPD decomposition results, one folder per run
  (named `V{vocab}_d{dim}_O{outputs}_F{facts}_s{seed}` plus variant suffixes).

## Layout note

These scripts were written to live in a folder that *contains* a clone of
param-decomp as a subfolder, e.g.:

```
VPD/
├── decompose.py, train.py, ...   (the files in this folder)
├── decomposition/
├── checkpoints/
└── param-decomp/                 (clone of this repo)
```

They reference it via `Path(__file__).parent / "param-decomp"`. To rerun them
from a checkout of this repo, either recreate that layout or adjust the `REPO`
path at the top of the `decompose*.py` scripts.
