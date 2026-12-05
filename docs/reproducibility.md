# Reproducibility

1. Obtain MovieLens-100K from the official GroupLens distribution. Do not commit the dataset to this repository.
2. Use the original research artifacts in Google Drive (`CP8339_Project`), especially `research/strict_split`, `research/baselines/validation_candidates.npz`, and `research/checkpointed_runs`.
3. Install dependencies with `pip install -r requirements.txt` and run `python -m pytest -q`.
4. `src/data.py` loads saved split and candidate artifacts; `src/training.py` exposes `configure_training(...)` and the original `train_research_bpr(...)` algorithm. Reconstruct the training-only negative eligibility from original ratings and user cutoffs before calling the trainer.
5. Do not execute the archived Colab development script top-to-bottom: it contains earlier exploratory experiments, reruns, and state-dependent cells.
6. Existing published metrics were recorded from the archived Colab workflow. Smoke tests validate utility behavior, not exact numerical reproduction of the twelve original checkpoints.

A full clean-room reproduction of every reported result has not yet been verified from these extracted modules. This is a transparent starting point, not a claim of end-to-end reproducibility.
