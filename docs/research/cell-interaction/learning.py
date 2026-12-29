"""Independent FP64 evaluation of every transmitted cell-learning checkpoint."""
from collections import Counter
import csv
import gzip
from itertools import product
from pathlib import Path
import sys
import numpy as np


def audit(rows):
    initial = list(product((0.3,0.85),(-0.5,0,0.5),*([(-6,-2,0,2,6)]*3)))
    plan = [("Fixed",0),*product(["Local","Both","NoMemory","NoRecurrent"],(64,512,2048))]
    expected = [(i,method,t) for i in range(len(initial)) for method,t in plan]
    assert [(int(r["id"]),r["credit"],int(r["step"])) for r in rows]==expected
    params=np.array([[float(r[k]) for k in "mbrac"] for r in rows])
    assert np.isfinite(params).all()
    assert (np.abs(params[:,1:])<=[3,16,16,16]).all()
    assert params[:,0].min()>=0 and params[:,0].max()<=1
    assert (params[::len(plan)]==np.asarray(initial)).all()
    for i,(_,method,_) in enumerate(expected):
        if method=="NoMemory":
            assert params[i,0]==0
        if method=="NoRecurrent":
            assert params[i,2]==0

    pairs = list(product([.25,1.],[-1.25,-.75],range(90,111),range(90,111)))
    first,second,fa,fb=np.asarray(pairs).T
    same=(first==.25)==(second==-1.25)
    novel=~(np.isin(fa,[95,105]) & np.isin(fb,[95,105]))
    assert same.sum()==882 and novel.sum()==1748
    first,second=first*fa/100,second*fb/100
    tolerance=0.000003
    worst=0.
    for start in range(0,len(rows),64):
        m,b,r,a,c=params[start:start+64].T[:,:,None]
        def step(x,z):
            u=1/(1+np.exp(-r*x-a*z-c))
            return (1-u)*x+u*np.tanh(m*x+z+b)
        y=step(step(0.,first),second)
        signed=np.where(same,y,-y)
        def column(k):
            return np.array([float(row[k]) for row in rows[start:start+len(y)]])
        for prefix,mask in [("",np.ones_like(novel)),("novel_",novel)]:
            low=y[:,mask & same].min(axis=1)
            high=y[:,mask & ~same].max(axis=1)
            if not prefix:
                assert np.max(abs(low-column("min_same")))<tolerance
                assert np.max(abs(high-column("max_different")))<tolerance
            gap=column(prefix+"gap")
            worst=max(worst,np.max(abs(low-high-gap)))
            assert np.array_equal(low-high>=.05,gap>=.05)
            n=column(prefix+"errors")
            # Near zero FP32 and FP64 can differ by one decision.
            assert ((signed[:,mask]<=-tolerance).sum(axis=1)<=n).all()
            assert ((signed[:,mask]<=tolerance).sum(axis=1)>=n).all()
    assert worst<2*tolerance
    print(len(rows),"rows; max absolute gap difference",float(worst))
    winners={}
    for mode,t in plan:
        subset=[r for r in rows if r["credit"]==mode and int(r["step"])==t]
        accepted={int(r["id"]) for r in subset if float(r["gap"])>=.05}
        winners[mode,t]=accepted
        held={int(r["id"]) for r in subset if float(r["novel_gap"])>=.05}
        fixed={int(r["id"]) for r in subset if int(r["errors"])==0}
        print(mode,t,len(accepted),len(held),len(fixed),len(fixed & accepted),
              max(float(r["gap"]) for r in subset))
        if mode in ("Local","Both") and t==2048:
            print("initial r",Counter(initial[i][2] for i in accepted))
            print("zero start",sum(initial[i][2:]==(0,0,0) for i in accepted))
    a,b=winners["Local",2048],winners["Both",2048]
    print("both",len(a&b),"local only",len(a-b),"two steps only",len(b-a))


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_suffix(".tsv.gz")
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as handle:
        audit(list(csv.DictReader(handle,delimiter="\t")))
