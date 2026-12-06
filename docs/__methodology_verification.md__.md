# Methodology Verification

This document clarifies the three ranking protocols used in the CP8339 BPR-MF negative-sampling study and records the remaining reproducibility limitation. Results are reported separately for MovieLens-100K and MovieLens-1M, using five sampling methods and three training seeds (42, 123, 999).

## Ranking evaluation protocols

| Protocol | Evaluation unit | Candidate set | Reported metrics |
|---|---|---|---|
| **Sampled-candidate** | One held-out positive interaction | The positive item plus 99 fixed sampled comparison items | HR@10, single-positive NDCG@10, MRR@10 |
| **Full mapped-catalogue, per-positive** | One held-out positive interaction | All mapped items except known training and validation positives; other test positives remain eligible | Per-positive HR@10, single-positive NDCG@10, MRR@10, rank distribution |
| **Full mapped-catalogue, user-level** | One user with all held-out test positives | All mapped items except known training and validation positives; all test positives count as relevant | Precision@10, Recall@10, multi-positive NDCG@10, MRR@10 |

In user-level evaluation, the model ranks the eligible catalogue once per user. Precision@10 is the number of relevant recommendations divided by 10; Recall@10 is that number divided by the user's test-positive count; NDCG@10 uses binary gains normalized by the user's ideal top-10 ordering; MRR@10 uses the first relevant recommendation. User-level metrics are averaged equally across users.

The two full-catalogue protocols cover the **mapped item universe**, not necessarily every original MovieLens-100K item. MovieLens-1M uses the mapped movie catalogue from its `movies.dat`. These protocols differ in evaluation unit and relevance definition; their NDCG and MRR values should not be treated as interchangeable. Sampled-candidate results are also not directly comparable in absolute magnitude to full-catalogue results.

## Reproducibility audit

Original MovieLens-100K checkpointed runs were compared with the unified reproduction using saved epoch histories, best-validation ranks, and configurations:

- **8 of 12** original four-method runs had exact validation-rank agreement.
- **3 additional runs** had over 94% rank agreement.
- **DNS M=20, seed 123** selected epoch 10 in the original run and epoch 9 in the unified rerun, with 28.44% exact rank agreement and a maximum epoch-level validation NDCG@10 difference of approximately 0.00283.
- Training losses were close, and the main comparative findings persisted. The precise source of the numerical divergence was **not established**. A saved-model audit found no maximum-score ties on the examined validation candidates, but this does not rule out differences during training.

Therefore, the unified notebook supports **substantive reproducibility**, not guaranteed bit-for-bit reproduction of every checkpoint. The audit did not independently compare the historical in-memory training and eligibility arrays.

## Interpretation and scope

- The fifth method, truncated soft-hard DNS, was introduced after the original four-method test results had been examined. Its later test results and unified reruns are **exploratory/post-hoc**, not a newly untouched confirmatory test.
- User-level full-catalogue evaluation was added as a complementary methodological analysis, without retraining the saved checkpoints.
- Hidden-positive enrichment is a **frozen-model validation audit**, not a direct count of hidden positives sampled throughout training.
- Pairwise calibration uses **constructed known-positive versus sampled-unobserved labels**, not verified human preference or click probabilities. ECE is sensitive to binning.
- Cross-dataset absolute metric values should not be compared as if user populations, splits, and catalogue sizes were identical.

See `results/methodology_verification/` for the checkpoint audit, per-user evaluation results, dataset summaries, and cross-dataset figure.
