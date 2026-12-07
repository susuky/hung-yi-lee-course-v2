"""Run: python speech.py. Tiny CTC lattice; exact enumeration supplies an oracle for prefix-beam search."""
import itertools,json,math
VOCAB=["_","a","b"] # _ is blank, removed AFTER merging consecutive repeated labels.
PROBABILITIES=[[0.60,0.35,0.05],[0.60,0.35,0.05],[0.60,0.35,0.05]]
REFERENCE="a"
def collapse(path):
    out=[];previous=None
    for label in path:
        if label!=previous and label!="_":out.append(label)
        previous=label
    return "".join(out)
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]
def exact(probabilities):
    totals={}
    for path in itertools.product(range(len(VOCAB)),repeat=len(probabilities)):
        weight=math.prod(probabilities[t][label] for t,label in enumerate(path))
        text=collapse([VOCAB[x] for x in path])
        totals[text]=totals.get(text,0.0)+weight
    return sorted(totals.items(),key=lambda item:item[1],reverse=True)
def run():
    greedy=collapse([VOCAB[max(range(len(VOCAB)),key=row.__getitem__)] for row in PROBABILITIES])
    ranking=exact(PROBABILITIES);best=ranking[0][0]
    return {"greedy":greedy,"best_sequence":best,"sequence_probabilities":ranking,
            "reference":REFERENCE,"greedy_cer":distance(greedy,REFERENCE)/len(REFERENCE),
            "best_cer":distance(best,REFERENCE)/len(REFERENCE),
            "repeat_checks":{"aaa":collapse("aaa"),"a_a":collapse("a_a"),"__a":collapse("__a")}}
if __name__=="__main__":print(json.dumps(run(),indent=2))
