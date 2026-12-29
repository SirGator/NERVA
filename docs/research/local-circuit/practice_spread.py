"""Measure how much of each post-growth window comes from repeated observations."""
from itertools import product
import numpy as np
from practice import FREQ, SEEDS, WARM, above, matches, signals, switched


def windows(side, matrix, width):
    events = np.repeat(np.arange(matrix.shape[1]), matrix.sum(axis=0).astype(int))[256:]
    current = events[:len(events)//width*width].reshape((-1,width))
    single = side[WARM:,0] != side[WARM:,1]
    fraction = single[current].mean(axis=1)
    # Each current event can be counted repeatedly against multiple older events.
    unique = 1 + np.count_nonzero(np.diff(current, axis=1), axis=1)
    return np.array([len(current), unique.sum(), fraction.sum(),
                     ((2*fraction - 1)**2).sum(), np.count_nonzero((fraction==0) | (fraction==1))])


def summarize(seeds=SEEDS):
    for freq in FREQ:
        summary = np.zeros((4,5))
        for seed in seeds:
            _,_,x = signals(seed,*freq)
            side = above(x,256)
            index = int(np.searchsorted(matches(side,4,"all").sum(axis=0).cumsum(),256))
            for j,(arm,width) in enumerate([("4",16), ("8",16), ("16",16), ("16",64)]):
                summary[j] += windows(side, switched(side, index, arm), width)
        assert np.all(summary[:,0]>0)
        print(freq, "4/16, 8/16, 16/16, 16/64")
        for n,u,q,r,c in summary:
            print(int(n), "distinct",round(u/n,3),"single",round(q/n,5),
                  "rms",round((r/n)**.5,4),"pure",round(c/n,5))


if __name__ == "__main__":
    summarize()
