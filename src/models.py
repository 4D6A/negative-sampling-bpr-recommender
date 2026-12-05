import torch
from torch import nn
from torch.nn import functional as F

class BPRMF(nn.Module):

    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim=16
    ):
        super().__init__()

        self.user_embeddings = nn.Embedding(
            num_users,
            embedding_dim
        )

        self.item_embeddings = nn.Embedding(
            num_items,
            embedding_dim
        )

        nn.init.normal_(
            self.user_embeddings.weight,
            std=0.01
        )

        nn.init.normal_(
            self.item_embeddings.weight,
            std=0.01
        )

    def score(self, users, items):

        user_vectors = self.user_embeddings(users)
        item_vectors = self.item_embeddings(items)

        scores = (
            user_vectors * item_vectors
        ).sum(dim=1)

        return scores

def bpr_loss(positive_scores, negative_scores):

    margin = positive_scores - negative_scores

    loss = -F.logsigmoid(margin).mean()

    return loss
