"""Reference sampler selection, matching the research training function."""
import numpy as np
import torch

def select_negative(user_id, eligible_items, model, rng, sampler="uniform", candidate_pool_size=None, exclude_top=0):
    eligible_items=np.asarray(sorted(eligible_items),dtype=np.int64)
    if sampler=="uniform": return int(rng.choice(eligible_items))
    if sampler not in {"dns","truncated_dns"}: raise ValueError("Unknown sampler")
    if candidate_pool_size is None or not 1 <= candidate_pool_size <= len(eligible_items): raise ValueError("Invalid candidate pool")
    if sampler=="truncated_dns" and not 0 < exclude_top < candidate_pool_size: raise ValueError("Invalid exclude_top")
    candidates=rng.choice(eligible_items,size=candidate_pool_size,replace=False)
    with torch.no_grad():
        scores=model.score(torch.full((candidate_pool_size,),int(user_id),dtype=torch.long),torch.tensor(candidates,dtype=torch.long)).numpy()
    order=np.argsort(-scores)
    return int(candidates[order[exclude_top if sampler=="truncated_dns" else 0]])
