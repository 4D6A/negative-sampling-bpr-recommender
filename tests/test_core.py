import numpy as np
import torch
from src.models import BPRMF, bpr_loss
from src.evaluation import calculate_ranking_metrics, evaluate_fixed_candidates
from src.calibration import fit_temperature, stable_nll, calculate_ece
from src.samplers import select_negative

def test_architecture_and_loss():
    m=BPRMF(942,1447,16)
    assert sum(p.numel() for p in m.parameters())==38224
    assert torch.isfinite(bpr_loss(torch.tensor([1.]),torch.tensor([0.])))

def test_ranking():
    r=np.array([1,10,11])
    v=calculate_ranking_metrics(r)
    assert np.isclose(v['HR@10'],2/3)
    m=BPRMF(2,4,16)
    ranks,metrics=evaluate_fixed_candidates(m,np.array([0]),np.array([[0,1,2,3]]))
    assert ranks.shape==(1,) and 1<=ranks[0]<=4

def test_sampler():
    m=BPRMF(2,10,16)
    rng=np.random.default_rng(42)
    for kind,pool,q in [('uniform',None,0),('dns',5,0),('truncated_dns',5,1)]:
        item=select_negative(0,{1,2,3,4,5,6},m,rng,kind,pool,q)
        assert item in {1,2,3,4,5,6}

def test_calibration():
    margins=np.array([-1.,-0.5,0.5,1.])
    labels=np.array([0.,0.,1.,1.])
    t=fit_temperature(margins,labels)
    assert t>0 and stable_nll(margins,labels,t)<=stable_nll(margins,labels)
    ece,_=calculate_ece(np.array([0.2,0.8]),np.array([0,1]))
    assert np.isfinite(ece)
