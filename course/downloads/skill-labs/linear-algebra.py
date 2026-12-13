"""Run: python linear-algebra.py. Edges use source -> destination; node 4 is dangling."""
import json
EDGES = {0:[1,2],1:[2],2:[0,3],3:[2,4],4:[]}
DAMPING = [0.5,0.85,0.95]
def step(rank,damping):
    n=len(rank);out=[(1-damping)/n]*n
    for source,weight in enumerate(rank):
        targets=EDGES[source] or list(range(n))
        for target in targets: out[target]+=damping*weight/len(targets)
    return out
def pagerank(damping,tolerance=1e-12):
    rank=[1/len(EDGES)]*len(EDGES)
    for k in range(1,10001):
        updated=step(rank,damping)
        change=sum(abs(a-b) for a,b in zip(rank,updated))
        rank=updated
        if change<tolerance: break
    return {"damping":damping,"rank":rank,"sum":sum(rank),"iterations":k,
            "l1_residual":sum(abs(a-b) for a,b in zip(rank,step(rank,damping)))}
def run():return {"uniform_one_step":step([0.2]*5,0.85),"runs":[pagerank(d) for d in DAMPING]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
