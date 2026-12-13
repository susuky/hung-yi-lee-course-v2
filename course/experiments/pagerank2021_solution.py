"""Run the 2021 HW4 interface: python PageRank.py input.json output.json."""
import json
import sys
import numpy as np

def pagerank(incoming,d=0.85,steps=50):
    n=len(incoming)
    if n==0:raise ValueError("input needs at least one page")
    B=np.zeros((n,n),dtype=float)
    for i,sources in enumerate(incoming):
        for j in sources:
            if isinstance(j,bool) or not isinstance(j,int) or not 0<=j<n:
                raise ValueError("page IDs must be integers in 0..n-1")
            B[i,j]=1.0
    outdegree=B.sum(axis=0)
    A=np.divide(B,outdegree[None,:],out=np.zeros_like(B),where=outdegree[None,:]>0)
    A[:,outdegree==0]=1.0/n
    score=np.full(n,1.0/n)
    for _ in range(steps):
        score=d*(A@score)+(1-d)/n
    return score

def main():
    if len(sys.argv)!=3:
        raise SystemExit("usage: python PageRank.py <input_file> <output_file>")
    with open(sys.argv[1],encoding="utf-8") as f:incoming=json.load(f)
    score=pagerank(incoming)
    order=np.argsort(-score,kind="stable").tolist()
    with open(sys.argv[2],"w",encoding="utf-8") as f:json.dump(order,f)
    print("Saved",len(order),"page IDs after 50 updates.")

if __name__=="__main__":main()
