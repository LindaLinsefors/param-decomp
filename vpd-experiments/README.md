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

## Running

The scripts locate the param-decomp library via the repo this folder lives in
(`Path(__file__).parent.parent`), so a plain clone of this branch works as-is.
The heavy scripts run on [Modal](https://modal.com) (`modal run decompose.py`
etc.) and log to wandb; the `visualize*.py` scripts run locally on the results
in `decomposition/`.
