# Continual Learning Experiments

PyTorch experiments on continual learning, focused on reducing catastrophic forgetting across sequential vision tasks.

## Projects inside

- [expert-gate](expert-gate/): Trains single-layer CNN autoencoders to pick the right task expert at test time and measures task relatedness across birds, flowers, and scenes datasets.
- [den-ewc-expert](den-ewc-expert/): Prototypes modular expert networks with Elastic Weight Consolidation (EWC), a gating network, and a router (`ewc.py`, `expert.py`, `gate.py`, `router.py`, `trainer.py`).
- [ewc_crossDomain](ewc_crossDomain/): Runs cross-domain CNN training with Fisher-information EWC regularization and plots task performance across domains.
- [thesis-ewc](thesis-ewc/): Compares three regularization methods side by side (`EWC`, `MAS`, and `SI`) in `EWC+MAS+SI_final.ipynb`.
- [alekhya-thesis-gpu](alekhya-thesis-gpu/): GPU script comparing different parameter-importance measures for EWC.

## Stack

- Python and PyTorch
- Jupyter Notebooks
- NumPy and Matplotlib

## Related work

- Main continual model merging research (`DAC-Merge` and `DAC-Budget` on CLIP-ViT) is in [cmm-depth-adaptive](https://github.com/alekhya03v/cmm-depth-adaptive).
