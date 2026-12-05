import numpy as np
from scipy.special import expit, log_expit
from scipy.optimize import minimize_scalar

def calculate_ece(probabilities, labels, n_bins=10):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    labels = np.asarray(
        labels,
        dtype=np.float64
    )

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )

    total_examples = len(probabilities)

    ece = 0.0

    bin_results = []

    for bin_index in range(n_bins):

        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index == n_bins - 1:

            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )

        else:

            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = mask.sum()

        if count == 0:
            continue

        mean_probability = (
            probabilities[mask].mean()
        )

        observed_frequency = (
            labels[mask].mean()
        )

        calibration_gap = abs(
            mean_probability - observed_frequency
        )

        ece += (
            count / total_examples
        ) * calibration_gap

        bin_results.append({
            "Bin": bin_index + 1,
            "Count": int(count),
            "Mean Probability": mean_probability,
            "Observed Frequency": observed_frequency,
            "Gap": calibration_gap
        })

    return ece, bin_results

def calculate_adaptive_ece(
    probabilities,
    labels,
    n_bins=10
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    labels = np.asarray(
        labels,
        dtype=np.float64
    )

    # Sort examples by predicted probability
    sorted_indices = np.argsort(
        probabilities
    )

    sorted_probabilities = probabilities[
        sorted_indices
    ]

    sorted_labels = labels[
        sorted_indices
    ]

    # Divide into approximately equal-sized bins
    probability_bins = np.array_split(
        sorted_probabilities,
        n_bins
    )

    label_bins = np.array_split(
        sorted_labels,
        n_bins
    )

    total_examples = len(probabilities)

    adaptive_ece = 0.0

    for probabilities_bin, labels_bin in zip(
        probability_bins,
        label_bins
    ):

        if len(probabilities_bin) == 0:
            continue

        mean_probability = (
            probabilities_bin.mean()
        )

        observed_frequency = (
            labels_bin.mean()
        )

        gap = abs(
            mean_probability - observed_frequency
        )

        adaptive_ece += (
            len(probabilities_bin)
            / total_examples
        ) * gap

    return float(adaptive_ece)

def fit_temperature(margins, labels):
    margins = np.asarray(margins, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    def objective(log_t):
        scaled = margins / np.exp(log_t)
        return float(-np.mean(labels * log_expit(scaled) + (1-labels) * log_expit(-scaled)))
    result = minimize_scalar(objective, bounds=(-5.,5.), method="bounded")
    if not result.success: raise RuntimeError(result.message)
    return float(np.exp(result.x))

def stable_nll(margins, labels, temperature=1.0):
    m=np.asarray(margins,dtype=np.float64)/temperature
    y=np.asarray(labels,dtype=np.float64)
    return float(-np.mean(y*log_expit(m)+(1-y)*log_expit(-m)))
