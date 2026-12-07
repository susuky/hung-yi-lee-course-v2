"""Unigram and additive bigram models fitted to the prepared training books."""
from pathlib import Path
import argparse,csv,json,math,time
import numpy as np

def lookup(keys,counts,query):
    query=np.asarray(query,dtype=np.int64);pos=np.searchsorted(keys,query)
    ix=np.minimum(pos,len(keys)-1)
    return np.where((pos<len(keys))&(keys[ix]==query),counts[ix],0)

def blocks(tokens,size=2000000):
    for start in range(0,len(tokens)-1,size):
        end=min(len(tokens)-1,start+size)
        a=np.asarray(tokens[start:end],dtype=np.int64);b=np.asarray(tokens[start+1:end+1],dtype=np.int64)
        use=b>=2
        yield a[use],b[use]

def train(data_dir,out,alphas=(.01,.1,1.)):
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    vocab=json.loads((data_dir/'vocabulary.json').read_text(encoding='utf-8'))['tokens'];V=len(vocab)
    tokens=np.load(data_dir/'train-tokens.npy',mmap_mode='r')
    keys=np.empty(0,np.int64);counts=np.empty(0,np.int64);row=np.zeros(V,np.int64);unigram=np.zeros(V,np.int64)
    for batch,(a,b) in enumerate(blocks(tokens),1):
        k,n=np.unique(a*V+b,return_counts=True)
        merged,inv=np.unique(np.r_[keys,k],return_inverse=True)
        new=np.zeros(len(merged),np.int64);np.add.at(new,inv,np.r_[counts,n])
        keys,counts=merged,new
        row+=np.bincount(a,minlength=V);unigram+=np.bincount(b,minlength=V)
        print(json.dumps({'event':'count','batch':batch,'distinct_bigrams':len(keys),'targets':int(counts.sum())}),flush=True)
    np.savez_compressed(out/'counts.npz',keys=keys,counts=counts,row_counts=row,unigram=unigram)
    alpha_uni=.1;total=int(unigram.sum());valid_tokens=np.load(data_dir/'validation-tokens.npy',mmap_mode='r')
    sums=np.zeros(len(alphas));unigram_sum=0.;nvalid=0
    for a,b in blocks(valid_tokens):
        c=lookup(keys,counts,a*V+b);den=row[a]
        for j,alpha in enumerate(alphas):sums[j]+=float(-np.log((c+alpha)/(den+alpha*(V-2))).sum())
        unigram_sum+=float(-np.log((unigram[b]+alpha_uni)/(total+alpha_uni*(V-2))).sum());nvalid+=len(b)
    candidates=[{'alpha':a,'nll_sum':float(s),'targets':nvalid,'mean_nll':float(s/nvalid),'perplexity':math.exp(s/nvalid)} for a,s in zip(alphas,sums)]
    best=min(candidates,key=lambda r:r['mean_nll'])
    report={'fit':'470 training books only; prepared train tokens','vocabulary_size':V,'output_vocabulary_size':V-2,'targets':total,'distinct_bigrams':len(keys),'alpha_candidates':candidates,'selected_alpha':best['alpha'],'selection':'minimum mean NLL on all52 validation books; no question answers used','unigram_alpha':alpha_uni,'unigram_validation':{'nll_sum':unigram_sum,'targets':nvalid,'mean_nll':unigram_sum/nvalid,'perplexity':math.exp(unigram_sum/nvalid)},'seconds':time.perf_counter()-t0}
    (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'event':'completed',**report}),flush=True);return report

def load_model(folder):
    folder=Path(folder);a=np.load(folder/'counts.npz');report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    return {k:a[k] for k in a.files}|{'report':report}

def sentence_terms(ids,model):
    ids=np.asarray(ids,np.int64);a=ids[:-1];b=ids[1:];r=model['report'];V=r['vocabulary_size'];alpha=r['selected_alpha']
    c=lookup(model['keys'],model['counts'],a*V+b);den=model['row_counts'][a]
    bi=np.log((c+alpha)/(den+alpha*(V-2)));uni=np.log((model['unigram'][b]+r['unigram_alpha'])/(r['targets']+r['unigram_alpha']*(V-2)))
    return bi,uni,c,den

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',default=str(Path(__file__).parent/'data'));ap.add_argument('--out',default=str(Path(__file__).parent/'count-model'));a=ap.parse_args();train(a.data,a.out)
