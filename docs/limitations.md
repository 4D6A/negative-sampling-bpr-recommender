# Limitations

- The benchmark ranks one positive against 99 sampled items, not the full catalogue.
- Unobserved comparisons are not verified dislikes; constructed pairwise labels are not real-world click probabilities.
- Calibration fitting and assessment are user-disjoint subsets of the validation period, not an independent future-time calibration test.
- ECE depends strongly on bin boundaries; Brier score and NLL are primary calibration metrics.
- User-clustered bootstrap intervals are conditional on the three trained seeds and fixed split.
- Training timing varies with Colab runtime conditions.
- The frozen-model HPER audit and separately trained model comparisons are distinct measurement contexts.
- Original exploratory notebook included earlier random-split experiments. Only the later strict timestamp-consistent protocol underlies the final results.
