# Continual Learning Experiments

Consolidated archive of PyTorch continual learning prototypes and M.Tech exploration scripts covering **EWC**, **MAS**, **SI**, **Expert Gate**, and cross-domain/modular routing experiments. My main thesis work (`DAC-Merge` & `DAC-Budget` on CLIP-ViT) lives in [`cmm-depth-adaptive`](https://github.com/alekhya03v/cmm-depth-adaptive).

## Contents

| Folder | Description | Primary Stack |
|---|---|---|
| [`expert-gate/`](expert-gate/) | Autoencoder-based expert gate and task-relatedness scripts (`birds`, `flowers`, `scenes`) | Python, PyTorch |
| [`den-ewc-expert/`](den-ewc-expert/) | Modular EWC expert router prototype (`ewc.py`, `expert.py`, `gate.py`, `router.py`, `trainer.py`) | Python, PyTorch |
| [`ewc_crossDomain/`](ewc_crossDomain/) | Cross-domain CNN Elastic Weight Consolidation (EWC) training and visualization scripts | Python, PyTorch |
| [`thesis-ewc/`](thesis-ewc/) | Combined continual learning regularization notebook (`EWC+MAS+SI_final.ipynb`) | Jupyter, PyTorch |
| [`alekhya-thesis-gpu/`](alekhya-thesis-gpu/) | GPU experiment comparing EWC parameter-importance measures (`ewc_differentparameterimportancemeasures.py`) | Python, PyTorch |

## Notes

- Preserved verbatim from the original standalone repositories as a unified archive so related experiments stay together.
- For clean, documented continual model merging benchmarks and Ablation tables (`T1–T14`), see [`cmm-depth-adaptive`](https://github.com/alekhya03v/cmm-depth-adaptive).
