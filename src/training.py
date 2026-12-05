import copy
import random
import time
import numpy as np
import pandas as pd
import torch
from .models import BPRMF, bpr_loss
from .evaluation import evaluate_fixed_candidates

def configure_training(train_pairs, eligible_negatives, val_users, val_candidates, user_count, item_count, batch_size=1024):
    """Supply the saved strict-split artifacts; does not train anything."""
    global research_train_pairs, strict_eligible_negatives, validation_users, validation_candidates, num_users, num_items, research_batch_size
    research_train_pairs=np.asarray(train_pairs,dtype=np.int64)
    strict_eligible_negatives=eligible_negatives
    validation_users=np.asarray(val_users,dtype=np.int64)
    validation_candidates=np.asarray(val_candidates,dtype=np.int64)
    num_users=int(user_count); num_items=int(item_count); research_batch_size=int(batch_size)

def train_research_bpr(
    sampler,
    seed=42,
    epochs=10,
    candidate_pool_size=None,
    exclude_top=0
):

    valid_samplers = {
        "uniform",
        "dns",
        "truncated_dns"
    }

    if sampler not in valid_samplers:
        raise ValueError(
            f"Sampler must be one of {valid_samplers}."
        )

    if sampler in {"dns", "truncated_dns"}:

        if candidate_pool_size is None:
            raise ValueError(
                "DNS requires candidate_pool_size."
            )

    if sampler == "truncated_dns":

        if exclude_top <= 0:
            raise ValueError(
                "Truncated DNS requires exclude_top > 0."
            )

        if exclude_top >= candidate_pool_size:
            raise ValueError(
                "exclude_top must be smaller than "
                "candidate_pool_size."
            )

    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Method-specific random generators
    shuffle_rng_local = np.random.default_rng(seed)
    sampler_rng_local = np.random.default_rng(seed)

    # Fresh model and optimizer
    model = BPRMF(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=16
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    best_ndcg = float("-inf")
    best_epoch = None
    best_state = None
    best_ranks = None
    best_metrics = None

    history = []

    for epoch in range(1, epochs + 1):

        model.train()

        epoch_start = time.perf_counter()

        shuffled_indices = (
            shuffle_rng_local.permutation(
                len(research_train_pairs)
            )
        )

        total_loss = 0.0
        total_margin = 0.0
        total_examples = 0

        for start in range(
            0,
            len(research_train_pairs),
            research_batch_size
        ):

            batch_indices = shuffled_indices[
                start:start + research_batch_size
            ]

            batch = research_train_pairs[
                batch_indices
            ]

            users = batch[:, 0]
            positive_items = batch[:, 1]

            negative_items = []

            for user_id in users:

                user_id = int(user_id)

                eligible_items = np.array(
                    sorted(
                        strict_eligible_negatives[
                            user_id
                        ]
                    ),
                    dtype=np.int64
                )

                if sampler == "uniform":

                    negative_item = int(
                        sampler_rng_local.choice(
                            eligible_items
                        )
                    )

                else:

                    candidates = (
                        sampler_rng_local.choice(
                            eligible_items,
                            size=candidate_pool_size,
                            replace=False
                        )
                    )

                    users_tensor_temp = torch.full(
                        (candidate_pool_size,),
                        user_id,
                        dtype=torch.long
                    )

                    items_tensor_temp = (
                        torch.tensor(
                            candidates,
                            dtype=torch.long
                        )
                    )

                    with torch.no_grad():

                        candidate_scores = (
                            model.score(
                                users_tensor_temp,
                                items_tensor_temp
                            ).numpy()
                        )

                    sorted_indices = np.argsort(
                        -candidate_scores
                    )

                    if sampler == "dns":

                        selected_index = (
                            sorted_indices[0]
                        )

                    else:

                        selected_index = (
                            sorted_indices[
                                exclude_top
                            ]
                        )

                    negative_item = int(
                        candidates[selected_index]
                    )

                negative_items.append(
                    negative_item
                )

            negative_items = np.asarray(
                negative_items,
                dtype=np.int64
            )

            users_tensor = torch.tensor(
                users,
                dtype=torch.long
            )

            positive_tensor = torch.tensor(
                positive_items,
                dtype=torch.long
            )

            negative_tensor = torch.tensor(
                negative_items,
                dtype=torch.long
            )

            positive_scores = model.score(
                users_tensor,
                positive_tensor
            )

            negative_scores = model.score(
                users_tensor,
                negative_tensor
            )

            loss = bpr_loss(
                positive_scores,
                negative_scores
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_count = len(users)

            total_loss += (
                loss.item() * batch_count
            )

            total_margin += (
                positive_scores.detach()
                - negative_scores.detach()
            ).sum().item()

            total_examples += batch_count

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        average_loss = (
            total_loss / total_examples
        )

        average_margin = (
            total_margin / total_examples
        )

        validation_ranks, validation_metrics = (
            evaluate_fixed_candidates(
                model=model,
                evaluation_users=validation_users,
                evaluation_candidates=(
                    validation_candidates
                ),
                k=10
            )
        )

        history.append({
            "epoch": epoch,
            "train_loss": average_loss,
            "train_margin": average_margin,
            "epoch_seconds": epoch_seconds,
            "val_HR@10": (
                validation_metrics["HR@10"]
            ),
            "val_NDCG@10": (
                validation_metrics["NDCG@10"]
            ),
            "val_MRR@10": (
                validation_metrics["MRR@10"]
            ),
            "val_mean_rank": (
                validation_metrics["Mean Rank"]
            ),
            "val_rank_90": (
                validation_metrics[
                    "90th Percentile Rank"
                ]
            )
        })

        current_ndcg = (
            validation_metrics["NDCG@10"]
        )

        if current_ndcg > best_ndcg:

            best_ndcg = current_ndcg
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_ranks = (
                validation_ranks.copy()
            )

            best_metrics = (
                validation_metrics.copy()
            )

        print(
            f"Epoch {epoch:2d} | "
            f"Loss {average_loss:.6f} | "
            f"Margin {average_margin:.6f} | "
            f"Val NDCG@10 "
            f"{validation_metrics['NDCG@10']:.4f} | "
            f"Val HR@10 "
            f"{validation_metrics['HR@10']:.4f} | "
            f"Time {epoch_seconds:.1f}s"
        )

    if best_state is None:
        raise RuntimeError(
            "No best checkpoint was selected."
        )

    model.load_state_dict(
        best_state
    )

    history_df = pd.DataFrame(
        history
    )

    result = {
        "sampler": sampler,
        "seed": seed,
        "candidate_pool_size": (
            candidate_pool_size
        ),
        "exclude_top": exclude_top,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_ranks": best_ranks,
        "history": history_df,
        "model": model
    }

    return result
