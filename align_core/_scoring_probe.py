import numpy as np
from sklearn.metrics import f1_score,matthews_corrcoef,roc_auc_score
from evaluate import scores,bootstrap_counts,holm
y=np.array([1,0,1,0,1,0])
z=np.array([1.,1.,-.4,-.6,0.,.5])
counts=np.array([[1,2,0,2,1,2],[1,1,1,1,1,1]], dtype=float)
for i,w in enumerate(counts):
    l=np.repeat(y,w.astype(int)); v=np.repeat(z,w.astype(int))
    expected=[f1_score(l,v>=0,average="macro"),f1_score(l,v>=0),f1_score(l,v>=0,pos_label=0),matthews_corrcoef(l,v>=0),roc_auc_score(l,v)]
    np.testing.assert_allclose(scores(y,z,counts)[i],expected)
    np.testing.assert_allclose(scores(y,z/2.,counts)[i],expected)
rows=[dict(source="SWE",family="a"),dict(source="SWE",family="a"),dict(source="SWE",family="b"),
      dict(source="CoCo",family="b"),dict(source="CoCo",family="c")]
w=bootstrap_counts(rows,np.random.default_rng(9),50)
assert np.all(w[:,0]==w[:,1]) and np.all(w[:,0]+w[:,2]==2) and np.all(w[:,3]+w[:,4]==2)
print("weighted metrics with ties, temperature invariance and paired family resampling passed")
