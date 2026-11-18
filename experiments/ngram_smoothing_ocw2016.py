"""Worked examples for the full NTU OCW 2016 Language Modelling lecture.
All text corpora below are authored teaching data. They are not the lecture's news corpus.
Run with .qa/torch-env/Scripts/python.exe experiments/ngram_smoothing_ocw2016.py
"""
from __future__ import annotations
import json,math,time,wave
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/ngram-smoothing-ocw2016'
FIG=ROOT/'assets/diagrams/ngram-smoothing-ocw2016'
AUDIO=ROOT/'assets/audio/ngram-smoothing-ocw2016'
BOS='<bos>';EOS='<eos>';UNK='<unk>'
SEED=2016

def relative(p):return p.relative_to(ROOT).as_posix()
def save_json(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def entropy(p):
    return -sum(float(x)*math.log2(float(x))for x in p if x>0)
def cross_entropy(p,q):
    return -sum(float(a)*math.log2(float(b))for a,b in zip(p,q)if a>0)

def information_examples():
    p=[.5,.25,.125,.125]
    distributions={'matched':p,'uniform':[.25]*4,'mismatch':[.125,.125,.25,.5]}
    rows=[]
    for name,q in distributions.items():
        ce=cross_entropy(p,q)
        rows.append({'name':name,'q':q,'cross_entropy_bits':ce,'perplexity':2**ce,'kl_bits':ce-entropy(p)})
    factors=[1/1024,1/512,1/256,1/128,1/256]
    h=-sum(math.log2(x)for x in factors)/len(factors)
    weighted_h=(10*1+1*4)/11
    return {'p':p,'entropy_bits':entropy(p),'rows':rows,
            'five_visible_factors':{'probabilities':factors,'bits':[-math.log2(x)for x in factors],
                'cross_entropy_bits':h,'perplexity':2**h,'sentence_probability':math.prod(factors)},
            'token_weighting':{'sentence_token_counts':[10,1],'sentence_pp':[2,16],
                'correct_cross_entropy_bits':weighted_h,'correct_pp':2**weighted_h,
                'arithmetic_mean_pp':9,'equal_sentence_mean_bits':2.5,'equal_sentence_geometric_pp':2**2.5}}

SPORTS=[
('球員 今天 練習 投籃',8),('球員 今天 練習 傳球',4),('教練 今天 安排 練習',4),
('球隊 今天 贏得 比賽',6),('球隊 明天 參加 比賽',3),('球員 明天 練習 投籃',3)]
BACKGROUND=[
('記者 今天 報導 天氣',40),('民眾 今天 關心 天氣',30),('記者 明天 報導 經濟',25),
('政府 今天 公布 政策',25),('民眾 明天 參加 會議',20),('政府 明天 安排 會議',20)]
DEV=[
'球員 今天 練習 投籃','球員 今天 練習 投籃','球員 明天 練習 傳球',
'球隊 明天 贏得 比賽','教練 明天 安排 練習','球隊 今天 參加 比賽',
'球員 今天 練習 傳球','教練 今天 安排 練習']
TEST=[
'球隊 今天 贏得 比賽','球員 明天 練習 傳球','球員 明天 練習 傳球',
'教練 今天 安排 比賽','球隊 明天 參加 比賽','球員 今天 參加 比賽']
def expand(weighted):
    return [s.split()for s,n in weighted for _ in range(n)]

class CountLM:
    """Fixed vocabulary, independent sentences, n-1 BOS context tokens, one scored EOS."""
    def __init__(self,corpus,order,vocab):
        self.order=order;self.vocab=list(vocab);self.vset=set(vocab)
        self.counts=defaultdict(Counter)
        for sentence in corpus:
            words=[w if w in self.vset else UNK for w in sentence]+[EOS]
            padded=[BOS]*(order-1)+words
            for i,w in enumerate(words):
                self.counts[tuple(padded[i:i+order-1])][w]+=1
        self.totals={h:sum(row.values())for h,row in self.counts.items()}
    def history(self,previous):
        if self.order==1:return ()
        h=[w if w in self.vset or w==BOS else UNK for w in previous]
        return tuple(([BOS]*(self.order-1)+h)[-(self.order-1):])
    def probability(self,previous,word,alpha=.1):
        h=self.history(previous);word=word if word in self.vset else UNK
        denominator=self.totals.get(h,0)+alpha*len(self.vocab)
        return (self.counts.get(h,{}).get(word,0)+alpha)/denominator if denominator else 0.
    def export(self):
        return {'order':self.order,'vocabulary':self.vocab,'observed_histories':len(self.counts),
                'observed_ngrams':sum(len(row)for row in self.counts.values()),
                'counts':[{'history':list(h),'total':self.totals[h],'next_counts':dict(sorted(row.items()))}
                          for h,row in sorted(self.counts.items())]}

def evaluate(corpus,probability,details=False):
    total_bits=0.;tokens=0;zeros=[];sentences=[]
    for sid,sentence in enumerate(corpus):
        prefix=[];factors=[];bits=0.;bad=False
        for word in list(sentence)+[EOS]:
            p=float(probability(prefix,word))
            factors.append({'history':list(prefix),'word':word,'p':p})
            if p<=0:
                zeros.append({'sentence':sid,'history':list(prefix),'word':word});bad=True
            else:bits-=math.log2(p)
            prefix.append(word);tokens+=1
        total_bits+=bits
        if details:sentences.append({'tokens':list(sentence),'factors':factors,
             'negative_log2_probability':None if bad else bits,'perplexity':None if bad else 2**(bits/(len(sentence)+1))})
    ce=total_bits/tokens if not zeros else None
    result={'sentences':len(corpus),'tokens_including_eos':tokens,'cross_entropy_bits':ce,
            'perplexity':None if ce is None else 2**ce,'zero_events':zeros}
    if details:result['sentence_details']=sentences
    return result

def ngram_experiment():
    sports=expand(SPORTS);background=expand(BACKGROUND)
    dev=[s.split()for s in DEV];test=[s.split()for s in TEST]
    vocab=sorted({w for sentence in sports+background for w in sentence}|{EOS,UNK})
    fits={name:{n:CountLM(corpus,n,vocab)for n in [1,2,3]}
          for name,corpus in [('sports',sports),('background',background),('pooled',sports+background)]}
    rows=[]
    for n in [1,2,3]:
        for alpha in [0.,1.,.1]:
            model=fits['sports'][n]
            rows.append({'name':f'sports_{n}gram_alpha{alpha:g}','order':n,'alpha':alpha,
                         **evaluate(test,lambda h,w,m=model,a=alpha:m.probability(h,w,a),details=True)})
    rows.append({'name':'pooled_3gram_alpha0.1','order':3,'alpha':.1,
                 **evaluate(test,lambda h,w:fits['pooled'][3].probability(h,w,.1),details=True)})
    rows.append({'name':'background_3gram_alpha0.1','order':3,'alpha':.1,
                 **evaluate(test,lambda h,w:fits['background'][3].probability(h,w,.1),details=True)})
    mixed_order=lambda h,w:.7*fits['sports'][3].probability(h,w,.1)+.3*fits['sports'][2].probability(h,w,.1)
    rows.append({'name':'sports_0.7trigram_0.3bigram','weights':[.7,.3],**evaluate(test,mixed_order,details=True)})
    grid=[]
    for lam in np.linspace(0,1,21):
        prob=lambda h,w,l=float(lam):l*fits['sports'][3].probability(h,w,.1)+(1-l)*fits['background'][3].probability(h,w,.1)
        grid.append({'sports_weight':float(lam),**evaluate(dev,prob)})
    best=min(grid,key=lambda x:x['cross_entropy_bits'])['sports_weight']
    domain_mix=lambda h,w:best*fits['sports'][3].probability(h,w,.1)+(1-best)*fits['background'][3].probability(h,w,.1)
    rows.append({'name':'dev_selected_domain_mix','sports_weight':best,**evaluate(test,domain_mix,details=True)})
    example=['教練','今天','安排','比賽']
    trace=[]
    for i,w in enumerate(example+[EOS]):
        h=example[:i];model=fits['sports'][2];ctx=model.history(h)
        trace.append({'history':list(ctx),'word':w,'history_count':model.totals.get(ctx,0),
             'ngram_count':model.counts.get(ctx,{}).get(w,0),
             'mle':model.probability(h,w,0),'add_one':model.probability(h,w,1),
             'add_point_one':model.probability(h,w,.1)})
    corpus={'description':'Self-authored tokenized Chinese teaching corpus. Every sentence is independent.',
            'sports_weighted':SPORTS,'background_weighted':BACKGROUND,'sports':sports,'background':background,
            'dev':dev,'test':test,'vocabulary':vocab,'bos':BOS,'eos':EOS,'unk':UNK}
    save_json(OUT/'corpus.json',corpus)
    exported={name:{str(n):m.export()for n,m in models.items()}for name,models in fits.items()}
    save_json(OUT/'fitted-counts.json',exported)
    return {'vocabulary':vocab,'vocab_size':len(vocab),'sports_sentences':len(sports),
            'background_sentences':len(background),'pooled_sentences':len(sports+background),
            'sports_tokens_including_eos':sum(len(s)+1 for s in sports),
            'pooled_tokens_including_eos':sum(len(s)+1 for s in sports+background),
            'dev_sentences':len(dev),'test_sentences':len(test),'test_tokens_including_eos':sum(len(s)+1 for s in test),
            'results':rows,'dev_lambda_grid':grid,'selected_sports_weight':best,
            'bigram_sentence_trace':trace,'observed_counts':{str(n):{'histories':len(fits['sports'][n].counts),'ngrams':sum(len(v)for v in fits['sports'][n].counts.values())}for n in [1,2,3]},
            'unknown_word_example':evaluate([['球員','今天','練習','擊球']],lambda h,w:fits['sports'][2].probability(h,w,.1),details=True)}

def fish_and_katz():
    fish=[10,3,2,1,1,1];nr=Counter(fish);nr[0]=994;total=sum(fish)
    raw=[]
    for r in sorted(nr):
        adjusted=Fraction((r+1)*nr.get(r+1,0),nr[r])
        raw.append({'count':r,'types':nr[r],'adjusted_count':float(adjusted),
                    'adjusted_count_fraction':str(adjusted),'per_type_probability':float(adjusted/total),
                    'group_probability':float(adjusted*nr[r]/total)})
    table={1:100,2:40,3:20,4:10,5:5,6:2,7:1,10:1};k=5
    a=Fraction((k+1)*table[k+1],table[1])
    discounts={r:(Fraction((r+1)*table[r+1],r*table[r])-a)/(1-a)if r<=k else Fraction(1)
               for r in table}
    freed=sum(Fraction(r*table[r])*(1-discounts[r])for r in table)
    row={'A':10,'B':3,'C':2,'D':1,'E':0,'F':0};den=sum(row.values())
    lower={'A':Fraction(4,10),'B':Fraction(2,10),'C':Fraction(15,100),'D':Fraction(1,10),'E':Fraction(1,10),'F':Fraction(5,100)}
    probs={w:Fraction(c,den)*discounts[c]for w,c in row.items()if c}
    reserved=1-sum(probs.values());unseen_lower=sum(q for w,q in lower.items()if not row[w])
    alpha=reserved/unseen_lower
    probs.update({w:alpha*lower[w]for w,c in row.items()if not c})
    assert sum(probs.values())==1 and freed==table[1]
    return {'fish':{'counts':fish,'observed_types':6,'possible_types':1000,'total':total,
                    'frequency_buckets':{str(r):n for r,n in sorted(nr.items())},
                    'unseen_mass':nr[1]/total,'per_unseen_type':nr[1]/total/nr[0],
                    'raw_good_turing':raw,'raw_probability_sum':sum(x['group_probability']for x in raw)},
            'katz':{'frequency_buckets':{str(r):n for r,n in table.items()},'sample_size':sum(r*n for r,n in table.items()),
                    'cutoff':k,'a':float(a),'discounts':{str(r):float(d)for r,d in discounts.items()},
                    'discount_fractions':{str(r):str(d)for r,d in discounts.items()},'freed_count':float(freed),
                    'history_counts':row,'history_total':den,'lower_order':{w:float(p)for w,p in lower.items()},
                    'reserved_mass':float(reserved),'unseen_lower_mass':float(unseen_lower),'alpha':float(alpha),
                    'probabilities':{w:float(p)for w,p in probs.items()},'probability_fractions':{w:str(p)for w,p in probs.items()},
                    'probability_sum':float(sum(probs.values()))}}

def class_model_example():
    transition={'names':.2,'actions':.3,'objects':.5}
    emissions={'names':{'小王':.6,'小林':.4},'actions':{'搭':.7,'開':.3},'objects':{'公車':.25,'火車':.75}}
    probabilities={w:transition[c]*p for c,words in emissions.items()for w,p in words.items()}
    extended={'小王':.54,'小林':.36,'小陳':.1}
    return {'class_probabilities':transition,'emissions':emissions,'word_probabilities':probabilities,
            'probability_sum':sum(probabilities.values()),'extended_name_emissions':extended,
            'new_name_probability':transition['names']*extended['小陳']}

def brown_statistics(sentences,clusters):
    mapping={w:f'c{i}'for i,group in enumerate(clusters)for w in group}
    mapping[BOS]='BOS';mapping[EOS]='EOS'
    words=Counter();pairs=Counter()
    for s in sentences:
        previous=BOS
        for w in list(s)+[EOS]:
            pairs[(previous,w)]+=1;words[w]+=1;previous=w
    cp=Counter();left=Counter();right=Counter()
    for (u,v),n in pairs.items():
        cu,cv=mapping[u],mapping[v];cp[(cu,cv)]+=n;left[cu]+=n;right[cv]+=n
    total=sum(pairs.values())
    mi=sum(n/total*math.log2(n*total/(left[u]*right[v]))for (u,v),n in cp.items())
    ll=0.
    for (u,v),n in pairs.items():
        cu,cv=mapping[u],mapping[v]
        pclass=cp[(cu,cv)]/left[cu];pemission=words[v]/right[cv]
        ll+=n*math.log2(pclass*pemission)
    word_h=entropy([n/total for n in words.values()])
    assert abs(ll/total-(mi-word_h))<1e-12
    return {'mi_bits':mi,'word_entropy_bits':word_h,'mean_log2_probability':ll/total,
            'training_pp':2**(-ll/total),'tokens_including_eos':total}

def brown_experiment():
    sentences=[]
    for person in ['小王','小林']:
        for verb in ['搭','開']:
            for vehicle in ['公車','火車']:sentences += [[person,verb,vehicle]]*3
        for obj in ['書','報紙']:sentences += [[person,'讀',obj]]*3
    clusters=[(w,)for w in sorted({w for s in sentences for w in s})]
    steps=[{'lexical_classes':len(clusters),'clusters':[list(c)for c in clusters],**brown_statistics(sentences,clusters)}]
    candidate_tables=[]
    while len(clusters)>1:
        candidates=[]
        for i,j in combinations(range(len(clusters)),2):
            merged=tuple(sorted(clusters[i]+clusters[j]))
            new=sorted([c for k,c in enumerate(clusters)if k not in [i,j]]+[merged])
            stats=brown_statistics(sentences,new)
            candidates.append({'merge':[list(clusters[i]),list(clusters[j])],'clusters':[list(c)for c in new],**stats})
        chosen=min(candidates,key=lambda x:(-round(x['mi_bits'],12),str(x['merge'])))
        candidate_tables.append({'before_classes':len(clusters),'candidates':candidates})
        loss=steps[-1]['mi_bits']-chosen['mi_bits']
        clusters=[tuple(c)for c in chosen['clusters']]
        steps.append({'lexical_classes':len(clusters),'mi_loss':loss,**chosen})
    assert all(b['training_pp']>=a['training_pp']-1e-12 for a,b in zip(steps,steps[1:]))
    save_json(OUT/'brown-training.json',{'sentences':sentences,'fixed_classes':[BOS,EOS],
              'criterion':'Maximum adjacent-class mutual information; deterministic ties rounded to 12 decimals.',
              'steps':steps,'candidate_tables':candidate_tables})
    return {'sentences':len(sentences),'unique_sentences':len({tuple(s)for s in sentences}),
            'lexical_vocabulary':sorted({w for s in sentences for w in s}),
            'fixed_classes':[BOS,EOS],'steps':steps}

def history_question():
    groups=[{'history':['廚師','今天','準備','開'],'next_counts':{'火':9,'車':1}},
            {'history':['司機','今天','準備','開'],'next_counts':{'火':1,'車':9}}]
    before=entropy([.5,.5]);after=entropy([.9,.1])
    return {'groups':groups,'same_last_two_tokens':['準備','開'],'question':'歷史第一個詞是廚師嗎？',
            'entropy_before_bits':before,'entropy_after_bits':after,'information_gain_bits':before-after}

def segmentation_example():
    text='研究生命起源'
    lexicon={'研究':.24,'生命':.30,'起源':.15,'研究生':.10,'命':.02,'其他':.19}
    paths=[]
    def visit(pos,tokens,p):
        if pos==len(text):
            paths.append({'tokens':tokens,'score':p,'negative_log2_score':-math.log2(p)});return
        for token,prob in lexicon.items():
            if text.startswith(token,pos):visit(pos+len(token),tokens+[token],p*prob)
    visit(0,[],1.)
    # Both complete paths have three tokens; score is a normalized three-token unigram model.
    dp=[-math.inf]*(len(text)+1);back=[None]*(len(text)+1);dp[0]=0.
    for end in range(1,len(text)+1):
        for token,p in lexicon.items():
            start=end-len(token)
            if start>=0 and text[start:end]==token and math.isfinite(dp[start]):
                value=dp[start]+math.log(p)
                if value>dp[end]:dp[end]=value;back[end]=(start,token)
    tokens=[];end=len(text)
    while end:
        start,token=back[end];tokens.append(token);end=start
    tokens.reverse()
    paths.sort(key=lambda x:-x['score'])
    return {'text':text,'characters':len(text),'lexicon':lexicon,'paths':paths,
            'viterbi_tokens':tokens,'viterbi_score':math.exp(dp[-1]),
            'viterbi_prefix_best_log_scores':[x if math.isfinite(x)else None for x in dp],
            'best_to_other_ratio':paths[0]['score']/paths[1]['score'],
            'same_raw_probability_different_units':{'characters':6,'negative_log2_probability':6,
               'char_tokens':6,'word_tokens':3,'char_pp':2.,'word_pp':4.,'bits_per_character':1.}}

def sound_example():
    sr=16000;n=sr;period=128
    pulses=np.zeros(n);pulses[::period]=1.
    rng=np.random.default_rng(SEED);noise=rng.normal(size=n)
    t=np.arange(960)/sr
    filt=np.exp(-t/.008)*np.sin(2*np.pi*500*t)+.4*np.exp(-t/.004)*np.sin(2*np.pi*1500*t)
    raw_voiced=np.convolve(pulses,filt)[:n];raw_unvoiced=np.convolve(noise,filt)[:n]
    gains=[.95/np.max(np.abs(x))for x in [raw_voiced,raw_unvoiced]]
    voiced=raw_voiced*gains[0];unvoiced=raw_unvoiced*gains[1]
    AUDIO.mkdir(parents=True,exist_ok=True)
    for name,x in [('voiced',voiced),('unvoiced',unvoiced)]:
        pcm=np.rint(np.clip(x,-1,1)*32767).astype('<i2')
        with wave.open(str(AUDIO/(name+'.wav')),'wb')as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(sr);wav.writeframes(pcm.tobytes())
    np.savez(OUT/'source-filter-signals.npz',pulses=pulses,noise=noise,filter_coefficients=filt,voiced=voiced,unvoiced=unvoiced)
    sample=voiced[1600:5696]
    ac=np.correlate(sample,sample,mode='full')[len(sample)-1:]
    ac/=ac[0]
    lag=int(np.argmax(ac[80:201])+80)
    return {'sample_rate':sr,'samples':n,'duration_seconds':1.,'seed':SEED,
            'period_samples':period,'period_ms':1000*period/sr,'fundamental_hz':sr/period,
            'autocorrelation_search_lags':[80,200],'estimated_period_samples':lag,'estimated_f0_hz':sr/lag,
            'autocorrelation_at_known_period':float(ac[period]),'filter_samples':len(filt),
            'filter_formula':'exp(-t/.008) sin(2 pi 500 t) + .4 exp(-t/.004) sin(2 pi 1500 t), t=0..959/16000',
            'peak_normalization_target':.95,'normalization_gains':gains,
            'voiced_wav':relative(AUDIO/'voiced.wav'),'unvoiced_wav':relative(AUDIO/'unvoiced.wav'),
            'signals':relative(OUT/'source-filter-signals.npz')}

def make_figures(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    FIG.mkdir(parents=True,exist_ok=True);files=[]
    def finish(fig,name):
        fig.tight_layout();p=FIG/name;fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);files.append(relative(p))
    info=result['information'];fig,ax=plt.subplots(1,2,figsize=(11,4))
    x=np.arange(4);width=.25
    for i,row in enumerate(info['rows']):ax[0].bar(x+(i-1)*width,row['q'],width,label=row['name'],color=['#216e8a','#e3ad39','#c25d55'][i])
    ax[0].set(xticks=x,xticklabels=['A','B','C','D'],ylabel='Assigned probability',title='Same true P; different model Q')
    ax[0].legend(fontsize=9)
    bars=ax[1].bar([r['name']for r in info['rows']],[r['cross_entropy_bits']for r in info['rows']],color=['#216e8a','#e3ad39','#c25d55'])
    for b,row in zip(bars,info['rows']):ax[1].text(b.get_x()+b.get_width()/2,b.get_height()+.035,f"PP={row['perplexity']:.3f}",ha='center')
    ax[1].set(ylabel='Cross entropy (bits/token)',ylim=(0,3.15),title=r'$PP=2^{H(P,Q)}$')
    finish(fig,'01-entropy-and-perplexity.png')
    ngr=result['ngram'];by={r['name']:r for r in ngr['results']}
    names=['sports_3gram_alpha1','sports_3gram_alpha0.1','pooled_3gram_alpha0.1','sports_0.7trigram_0.3bigram','dev_selected_domain_mix']
    labels=['Sports\nadd-1','Sports\nadd-0.1','Pooled\nadd-0.1','Sports\n3/2-gram mix','Dev-selected\ndomain mix']
    fig,ax=plt.subplots(figsize=(10,4.3));bars=ax.bar(labels,[by[k]['perplexity']for k in names],color=['#9eafbc','#216e8a','#c25d55','#4a9583','#e3ad39'])
    for b,k in zip(bars,names):ax.text(b.get_x()+b.get_width()/2,b.get_height(),f" {by[k]['perplexity']:.3f}",ha='center',va='bottom')
    ax.set(ylabel='Test perplexity (EOS included)',title=f"Fixed vocabulary V={ngr['vocab_size']}; same six test sentences")
    ax.margins(y=.15);finish(fig,'02-domain-and-smoothing.png')
    fish=result['discounting']['fish'];fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    ax[0].bar(['10','3','2','1a','1b','1c'],fish['counts'],color='#216e8a')
    ax[0].set(xlabel='Six observed fish species (count labels)',ylabel='Observed count',title='18 fish; 3 singleton species')
    mass=[1-fish['unseen_mass'],fish['unseen_mass']]
    ax[1].bar(['Reserved target','Raw bucket formula'],[mass[0],sum(r['group_probability']for r in fish['raw_good_turing']if r['count']>0)],label='Observed species',color='#216e8a')
    ax[1].bar(['Reserved target','Raw bucket formula'],[mass[1],mass[1]],bottom=[mass[0],sum(r['group_probability']for r in fish['raw_good_turing']if r['count']>0)],label='Unseen species',color='#e3ad39')
    ax[1].axhline(1,color='#555',ls='--',lw=1);ax[1].text(1,.49,'Total = 8/18',ha='center')
    ax[1].set(ylim=(0,1.16),ylabel='Total probability mass',title='Empty frequency buckets break the raw estimate')
    ax[1].legend(fontsize=9,loc='upper right');finish(fig,'03-good-turing-fish.png')
    katz=result['discounting']['katz'];fig,ax=plt.subplots(figsize=(10,4.4))
    names=list(katz['history_counts']);x=np.arange(len(names))
    ax.bar(x-.2,[katz['history_counts'][w]/katz['history_total']for w in names],.4,label='MLE',color='#9eafbc')
    ax.bar(x+.2,[katz['probabilities'][w]for w in names],.4,label='Katz',color='#216e8a')
    ax.set(xticks=x,xticklabels=names,ylabel='P(next token | this history)',title=f"Reserved mass={katz['reserved_mass']:.6f}; alpha={katz['alpha']:.6f}")
    ax.legend();finish(fig,'04-katz-normalized-row.png')
    steps=result['brown']['steps'];fig,ax=plt.subplots(1,2,figsize=(11,4.2));x=[s['lexical_classes']for s in steps]
    ax[0].plot(x,[s['mi_bits']for s in steps],'o-',color='#216e8a');ax[0].set(xlabel='Lexical classes (BOS/EOS fixed)',ylabel='Adjacent-class MI (bits)',title='Merge with the least MI loss')
    ax[1].plot(x,[s['training_pp']for s in steps],'o-',color='#c25d55');ax[1].set(xlabel='Lexical classes (BOS/EOS fixed)',ylabel='Training perplexity',title='Coarser classes can cost information')
    for a in ax:a.set_xticks(x);a.invert_xaxis();a.grid(alpha=.2)
    finish(fig,'05-brown-class-merges.png')
    seg=result['segmentation'];fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    ax[0].bar(['2+2+2 characters','3+1+2 characters'],[p['score']for p in seg['paths']],color=['#216e8a','#c25d55'])
    ax[0].set(ylabel='Three-token unigram score',title='Best complete path beats the longest first token')
    for i,p in enumerate(seg['paths']):ax[0].text(i,p['score'],f" {p['score']:.4f}",ha='center',va='bottom')
    ax[0].margins(y=.2);ax[1].bar(['6 character tokens','3 word tokens'],[2,4],color=['#4a9583','#e3ad39'])
    ax[1].set(ylabel='Per-token perplexity',title='Same 6-bit raw-text probability; 1 bit/character')
    finish(fig,'06-segmentation-and-units.png')
    sounds=np.load(ROOT/result['sound']['signals']);sr=result['sound']['sample_rate']
    start,stop=1600,2240;ms=(np.arange(start,stop)-start)/sr*1000
    fig,ax=plt.subplots(3,1,figsize=(11,7),sharex=True)
    ax[0].stem(ms,sounds['pulses'][start:stop],linefmt='#216e8a',markerfmt=' ',basefmt=' ')
    ax[0].set(ylabel='Excitation',title='Periodic excitation: 128 samples = 8 ms = 125 Hz')
    ax[1].plot(ms,sounds['voiced'][start:stop],color='#216e8a');ax[1].set(ylabel='Voiced output',title='Pulse train through the fixed two-resonance FIR filter')
    ax[2].plot(ms,sounds['unvoiced'][start:stop],color='#c25d55');ax[2].set(ylabel='Noise output',xlabel='Time within a 40 ms excerpt',title='Noise through the same filter; each audio peak normalized to 0.95')
    finish(fig,'07-source-filter-waveforms.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    for name,color in [('voiced','#216e8a'),('unvoiced','#c25d55')]:
        s=sounds[name];spectrum=np.abs(np.fft.rfft(s*np.hanning(len(s)),n=32768))
        freqs=np.fft.rfftfreq(32768,1/sr);db=20*np.log10(np.maximum(spectrum/spectrum.max(),1e-6))
        ax[0].plot(freqs,db,label=name,color=color,alpha=.8,lw=.8)
    ax[0].set(xlim=(0,2500),ylim=(-80,3),xlabel='Frequency (Hz)',ylabel='dB relative to each signal peak',title='Harmonic spacing versus continuous noise spectrum');ax[0].legend()
    h=sounds['filter_coefficients'];hf=np.abs(np.fft.rfft(h,n=32768));freqs=np.fft.rfftfreq(32768,1/sr)
    ax[1].plot(freqs,20*np.log10(np.maximum(hf/hf.max(),1e-6)),color='#4a9583')
    ax[1].set(xlim=(0,2500),ylim=(-80,3),xlabel='Frequency (Hz)',ylabel='Filter magnitude (relative dB)',title='The same filter shapes both sources')
    finish(fig,'08-source-filter-spectra.png')
    return files

def run():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    result={'description':'Full-lecture worked examples; authored corpora, count-based fits, greedy Brown training and explicit source/filter signals.',
            'source_video_id':'ITr78pONXLw','source_lecturer':'李琳山','seed':SEED,
            'information':information_examples(),'ngram':ngram_experiment(),'discounting':fish_and_katz(),
            'class_example':class_model_example(),'brown':brown_experiment(),'history_question':history_question(),
            'segmentation':segmentation_example(),'sound':sound_example()}
    result['figures']=make_figures(result);result['elapsed_seconds']=time.perf_counter()-started
    save_json(OUT/'results.json',result)
    return result

if __name__=='__main__':
    r=run()
    print(json.dumps({'elapsed_seconds':r['elapsed_seconds'],'vocab_size':r['ngram']['vocab_size'],
        'test_pp':{x['name']:x['perplexity']for x in r['ngram']['results']},
        'chosen_domain_weight':r['ngram']['selected_sports_weight'],
        'katz_sum':r['discounting']['katz']['probability_sum'],
        'brown':[{k:s[k]for k in ['lexical_classes','mi_bits','training_pp']}for s in r['brown']['steps']],
        'pitch':r['sound']['estimated_f0_hz'],'figures':r['figures']},ensure_ascii=False),flush=True)
