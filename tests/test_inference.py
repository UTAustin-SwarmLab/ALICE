import numpy as np
import pytest
from alice.api import ALICE
from alice.decoder import decode_graph
from alice.metrics import graph_metrics

class ToyALICE(ALICE):
    def __init__(self):
        self.decoder = {"selected":"global", "global_threshold":0.6}

    def _base(self, table, target=None):
        # Directed scores tied to column identity let us test scattering.
        ids = table[0]
        logits = (ids[:,None] - ids[None,:]).astype(np.float32)
        if target is not None:
            logits = logits + (ids[:,None] == ids[target]).astype(np.float32)
        scores = 1/(1+np.exp(-logits))
        np.fill_diagonal(logits,0)
        np.fill_diagonal(scores,0)
        return scores,logits

def test_scattering_and_uncovered_pairs():
    x=np.tile(np.arange(6,dtype=np.float32),(3,1))
    result=ToyALICE().predict(x,mode="subgraph_null_permutation",n_permutations=1,subgraph_size=3)
    observed=result.coverage>0
    expected=x[0,:,None]-x[0,None,:]
    np.testing.assert_array_equal(result.logits[observed],expected[observed])
    unseen=(~observed)&(~np.eye(6,dtype=bool))
    np.testing.assert_array_equal(result.scores[unseen],np.full(unseen.sum(),0.5))
    assert np.count_nonzero(result.coverage)==6

def test_target_average_is_probability_average():
    x=np.tile(np.arange(4,dtype=np.float32),(3,1))
    model=ToyALICE()
    result=model.predict(x,mode="target_permutation",n_permutations=20)
    expected=np.mean([model._base(x,t)[0] for t in result.metadata['targets']],axis=0)
    np.testing.assert_array_equal(result.scores,expected)
    assert result.metadata['calls']==4

def test_decoder_strict_threshold_and_reciprocal_tie():
    s=np.array([[0,.8,.6],[.8,0,.9],[.1,.95,0]])
    a=decode_graph(s,.6)
    np.testing.assert_array_equal(a,[[0,1,0],[0,0,0],[0,1,0]])

def test_graph_reversal_counts_twice():
    truth=np.array([[0,1],[0,0]])
    pred=truth.T
    m=graph_metrics(pred.astype(float),pred,truth)
    assert m['ordered_shd']==2 and m['f1']==0 and m['orientation']==0

@pytest.mark.parametrize('kwargs',[{'mode':'unknown'},{'mode':'target'},
    {'mode':'null_target','target':1},{'n_permutations':0},{'subgraph_size':1}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):ToyALICE().predict(np.ones((4,3)),**kwargs)
