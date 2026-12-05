# Negative Sampling in BPR Recommender Systems

Research project investigating how negative-sampling hardness affects sampled-candidate ranking, hidden-positive enrichment, computational cost, and constructed pairwise calibration in Bayesian Personalized Ranking matrix factorization (BPR-MF).

## Final held-out test results

Mean across three training seeds (42, 123, 999); one positive and 99 sampled comparison items per test case.

| Method | HR@10 | NDCG@10 | MRR@10 |
|---|---:|---:|---:|
| Uniform | 0.3915 | 0.2045 | 0.1482 |
| Greedy DNS M=5 | 0.4445 | 0.2355 | 0.1724 |
| Greedy DNS M=20 | 0.4425 | **0.2416** | **0.1804** |
| Truncated DNS M=20 q=1 | **0.4480** | 0.2319 | 0.1669 |

DNS M=20 leads test NDCG@10 and MRR@10; DNS M=5 has the best mean and 90th-percentile positive ranks. Truncation changes the trade-off. Calibration of constructed preference pairs favors uniform BPR-MF after per-model temperature scaling, but these are **not** real click probabilities.

## Implementation

- `src/models.py`: original BPR-MF architecture and BPR loss
- `src/training.py`: extracted checkpoint-selecting training loop and explicit artifact configuration
- `src/samplers.py`: standalone reference sampler selection
- `src/evaluation.py`: fixed-candidate ranking and metrics
- `src/calibration.py`: ECE, adaptive ECE, stable NLL, temperature fitting
- `src/data.py`: loading saved research artifacts
- `tests/`: small deterministic smoke tests

Run `pip install -r requirements.txt` then `python -m pytest -q`.

## Data and scientific scope

MovieLens-100K (GroupLens); 703 users and 41,644 / 5,285 / 5,315 train / validation / test positives under a strict timestamp-consistent split. See [methodology](docs/methodology.md), [reproducibility status](docs/reproducibility.md), and [limitations](docs/limitations.md).

This repository package is an extracted, testable starter from the development archive. Exact full-pipeline reproduction still requires the saved experimental artifacts and additional integration verification. The original dataset and organizational files are not included.
