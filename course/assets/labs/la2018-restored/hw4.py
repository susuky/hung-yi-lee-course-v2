"""2018 HW4: complete the three TODOs using the original file orientation."""
from pathlib import Path
import sys
import numpy as np

def load(fname):
    lines=Path(fname).read_text().splitlines()
    g=np.zeros((len(lines),len(lines)))
    for line in lines:
        nodes=[int(v) for v in line.split(",")]
        for destination in nodes[1:]:
            g[destination,nodes[0]]=1
    return g

def get_tran(g):
    # All 11 supplied graphs have at least one outgoing edge per node.
    return g/g.sum(axis=0,keepdims=True)

def dist(a,b):
    return float(np.sum(np.abs(a-b)))

def cal_rank(t,d=.85,max_iterations=1000,alpha=.001,initial=None):
    n=len(t)
    r=np.full(n,1/n) if initial is None else np.array(initial,dtype=float)
    history=[]
    for iteration in range(1,max_iterations+1):
        new=d*(t@r)+(1-d)/n
        change=dist(new,r)
        history.append(change)
        r=new
        if change<=alpha:
            break
    return r

def save(t,r,folder="."):
    folder=Path(folder)
    np.savetxt(folder/"1.txt",t,fmt="%.17g")
    np.savetxt(folder/"2.txt",r,fmt="%.17g")

def main():
    g=load(sys.argv[1]);t=get_tran(g);r=cal_rank(t)
    save(t,r,Path(__file__).resolve().parent)
    print("nodes:",len(r))
    print("rank sum:",float(r.sum()))

if __name__=="__main__":
    main()
