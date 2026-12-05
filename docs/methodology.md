# Methodology

The final research uses 703 MovieLens-100K users with at least 20 positive ratings (4 or 5). Timestamp groups are kept intact in each user's approximately 80/10/10 chronological split. The recorded final split contains 41,644 train, 5,285 validation, and 5,315 test positive interactions.

Training excludes known training positives and neutral (rating 3) items from negative eligibility. Future positives are **not** removed from training negative eligibility. Fixed validation and test candidate lists each contain one held-out positive at index zero plus 99 sampled comparison items. Models use 16-dimensional BPR matrix factorization, Adam with learning rate 0.001, batch size 1024, ten epochs, and validation NDCG@10 checkpoint selection.

Four core methods are compared at seeds 42, 123, and 999: uniform, greedy DNS M=5, greedy DNS M=20, and truncated DNS M=20 q=1. User-clustered paired bootstrap intervals average per-user differences across these seeds. Calibration fits temperature on 3,612 constructed validation pairs and assesses it on 1,673 pairs from disjoint users.
