import numpy as np
import torch

def calculate_ranking_metrics(ranks, k=10):

    ranks = np.asarray(ranks)

    hits = ranks <= k

    hr = hits.mean()

    ndcg = np.mean(
        np.where(
            hits,
            1.0 / np.log2(ranks + 1),
            0.0
        )
    )

    mrr = np.mean(
        np.where(
            hits,
            1.0 / ranks,
            0.0
        )
    )

    return {
        f"HR@{k}": hr,
        f"NDCG@{k}": ndcg,
        f"MRR@{k}": mrr,
        "Mean Rank": ranks.mean(),
        "Median Rank": np.median(ranks),
        "90th Percentile Rank": np.percentile(ranks, 90)
    }

def evaluate_fixed_candidates(
    model,
    evaluation_users,
    evaluation_candidates,
    k=10
):

    model.eval()

    positive_ranks = []

    with torch.no_grad():

        for user_id, candidates in zip(
            evaluation_users,
            evaluation_candidates
        ):

            users_tensor = torch.full(
                (len(candidates),),
                int(user_id),
                dtype=torch.long
            )

            items_tensor = torch.tensor(
                candidates,
                dtype=torch.long
            )

            scores = model.score(
                users_tensor,
                items_tensor
            ).numpy()

            ranking = np.argsort(-scores)

            positive_rank = int(
                np.where(ranking == 0)[0][0]
            ) + 1

            positive_ranks.append(positive_rank)

    positive_ranks = np.asarray(
        positive_ranks,
        dtype=np.int64
    )

    metrics = calculate_ranking_metrics(
        positive_ranks,
        k=k
    )

    return positive_ranks, metrics
