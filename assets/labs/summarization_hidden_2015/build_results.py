from pathlib import Path
import numpy as np
from summarization_examples import *
ROOT=Path(__file__).parent
def make_documents():
    # Explicitly constructed teaching corpus, not the NTU spoken-document corpus.
    subjects=[('solar plant','battery storage'),('city metro','bus service'),('school library','science laboratory'),
              ('river flood','rescue team'),('hospital clinic','medical training'),('local orchard','farm market'),
              ('ocean sensor','storm forecast'),('public housing','community park'),('wind turbine','power grid'),
              ('museum exhibit','art workshop'),('water pipeline','reservoir level'),('rail station','ticket system')]
    feature_sets=[
      [[.9,.9],[.84,.7],[.72,.4],[.40,.2]],[[.63,.9],[.88,.7],[.45,.4],[.79,.2]],
      [[.76,.9],[.74,.7],[.69,.4],[.35,.2]],[[.5,.9],[.83,.7],[.80,.4],[.58,.2]],
      [[.91,.9],[.82,.7],[.65,.4],[.61,.2]],[[.52,.9],[.86,.7],[.74,.4],[.47,.2]],
      [[.88,.9],[.69,.7],[.61,.4],[.60,.2]],[[.57,.9],[.79,.7],[.45,.4],[.85,.2]],
      [[.82,.9],[.79,.7],[.73,.4],[.39,.2]],[[.49,.9],[.81,.7],[.78,.4],[.60,.2]],
      [[.85,.9],[.78,.7],[.68,.4],[.47,.2]],[[.55,.9],[.84,.7],[.58,.4],[.80,.2]]]
    golds=[[1,0,1,0],[0,1,0,1],[1,0,1,0],[0,1,1,0],[1,0,1,0],[0,1,1,0],
           [1,0,1,0],[0,1,0,1],[1,0,1,0],[0,1,1,0],[1,0,1,0],[0,1,0,1]]
    docs=[]
    for i,((a,b),features,gold) in enumerate(zip(subjects,feature_sets,golds)):
        texts=[a+' opens today',a+' launched today',b+' gains funding',b+' receives funding']
        docs.append(dict(id=f'custom-{i:02d}',tokens=[t.split() for t in texts],lengths=[4]*4,budget=8,
                         sentence_features=features,feature_names=['custom_salience','normalized_position'],
                         topics=[[.95,.05],[.85,.15],[.1,.9],[.2,.8]],gold=gold,
                         split='train' if i<8 else 'validation' if i<10 else 'test'))
    return docs

def evaluate(config=None):
    cfg=dict(mmr_alpha=.7,mmr_limit=3,redundancy_penalty=.6,purity_bits=[0,1,1,1,1,0,0],C=2.0,cccp_rounds=10)
    if config: cfg.update(config)
    R={}
    origin=lambda text:dict(source=text)
    ex=enumerate_subsets([1,1,1,1],np.zeros((4,4)).tolist(),[5,4,3,4],7)
    ex.update(origin('Custom four-utterance length example; lecture p4–5,18 length budget.'))
    ex['ratio_example']={'document_units':87,'ratio':.1,'real_budget':8.7,'integer_maximum':8}
    ex['feature_dimensions']={'PLSA':32,'document_similarity':1,'pause':12,'duration':15,'pitch':20,'energy':13,'key_terms':2,'length':1,'position':1,'sum_tfidf':1}
    ex['feature_total']=sum(ex['feature_dimensions'].values());R['length_and_features']=ex
    rel=[.85,.8,.95,.75,.2];sim=[[1,.15,.95,.1,.1],[.15,1,.1,.6,.2],[.95,.1,1,.15,.1],[.1,.6,.15,1,.2],[.1,.2,.1,.2,1]]
    R['mmr_selection']={**origin('Custom similarities and relevance follow original lecture 3→2→4 selection; MMR1998 p1.'),'inputs':dict(relevance=rel,similarity=sim,alpha=cfg['mmr_alpha'],limit=cfg['mmr_limit']),'mmr':mmr(rel,sim,cfg['mmr_alpha'],cfg['mmr_limit']),'global_pair_sum_greedy':greedy(rel,sim,[1]*5,cfg['mmr_limit'],cfg['redundancy_penalty'])}
    rel=[3,2,2];sim=np.zeros((3,3)).tolist();length=[4,3,2];K=5
    R['original_knapsack']={**origin('McDonald2007 p6 original A/B/C example.'),'exact':enumerate_subsets(rel,sim,length,K),'greedy':greedy(rel,sim,length,K),'dp':prefix_dp(rel,sim,length,K),'ilp':ilp(rel,sim,length,K)}
    rel=[5,4,3];sim=[[0,4,4],[4,0,0],[4,0,0]];length=[1]*3;K=2
    R['redundancy_breaks_dp']={**origin('Custom counterexample for McDonald2007 p5 broken optimal substructure.'),'exact':enumerate_subsets(rel,sim,length,K),'greedy':greedy(rel,sim,length,K),'dp':prefix_dp(rel,sim,length,K),'ilp':ilp(rel,sim,length,K)}
    doc=make_documents()[0];s=[1,0,1,0];H=[[0,2],[2,4]];w=np.array([.7,.2,.4,.3,.1,-.15,.2,.05])
    phi=joint_features(doc,s,H);cf=cluster_features(s,H,doc['topics'])
    R['joint_linear_score']={**origin('Custom inputs for lecture p18–22 and p25–30; unordered pairs and explicit paper2013 F1/F2.'),'inputs':dict(document=doc,mask=s,partition=H,weights=w),'phi':phi,'coordinate_contributions':w*phi,'score':float(w@phi),'feature_groups':{'importance':float(w[:2]@phi[:2]),'negative_redundancy':float(w[2]*phi[2]),'compatibility':float(w[3:6]@phi[3:6]),'cluster_quality':float(w[6:]@phi[6:])},'clusters':cf}
    bits=cfg['purity_bits'];n=len(bits);topics=[[1.,0.]]*n
    sourceH=[[[0,4],[4,7]],[[0,1],[1,5],[5,7]]] if n==7 else [ [[0,n]],[[i,i+1] for i in range(n)]]
    rr=[]
    for h in partitions(n):
        c=cluster_features(bits,h,topics);rr.append(dict(partition=h,purity_sum=c['purity_sum'],cluster_count=len(h)))
    R['lecture_purity']={**origin('Lecture p27/frame2190 source max(selected fraction,unselected fraction), source0111100.'),'inputs':dict(bits=bits,source_partitions=sourceH),'source_cases':[cluster_features(bits,h,topics) for h in sourceH],'all_partitions':rr,'maximum':max(x['purity_sum'] for x in rr),'length_three_to_ten_partitions':partitions(n,3,10)}
    R['paper_inclusion_features']={**origin('Shiang2013 p3 all-selected / none-selected / selected utterances with selected immediate neighbour; custom bit patterns to show counts.'),'inputs':dict(patterns=[[1,1,1],[1,0,1],[0,0,0],[1,1,0,1,1]],topics=[[1.,0.]]*5),'rows':[dict(bits=b,features=cluster_features(b,[[0,len(b)]],[[1.,0.]]*len(b))) for b in [[1,1,1],[1,0,1],[0,0,0],[1,1,0,1,1]]]}
    partitions31=[[[0,3]],[[0,1],[1,3]],[[0,2],[2,3]],[[0,1],[1,2],[2,3]]]
    rows31=[dict(mask=[1,0,1],partition=h,score=v) for h,v in zip(partitions31,[.1,.9,.4,-.2])]+[dict(mask=[0,1,0],partition=h,score=v) for h,v in zip(partitions31,[.5,.7,-.4,-.8])]
    partitions35=[partitions31[i] for i in [0,2,1,3]]
    R['source_latent_score_tables']={**origin('Original lecture p31 and35; independently supplied illustrative scores, not one fitted W.'),'page31':rows31,'page31_best':rows31[firstmax([r['score'] for r in rows31])],'page35_gold':[1,1,0],'page35':[dict(partition=h,score=v) for h,v in zip(partitions35,[.1,.9,.4,-.2])],'page35_best_partition':partitions35[1],'page31_other_partial_examples':{'111':-.3,'000':.6}}
    ref='police killed the gunman'.split();cc=['police kill the gunman','the gunman kill police','the gunman police killed'];rs=[]
    for text in cc:
        cand=text.split();l=lcs(cand,ref);cb=Counter(combinations(cand,2));rb=Counter(combinations(ref,2));over=sum((cb&rb).values())
        rs.append(dict(candidate=cand,rouge1=ngram_score(cand,ref),rouge2=ngram_score(cand,ref,2),lcs=l,rougeL=prf(l['length'],len(cand),len(ref)),skip_bigram=prf(over,sum(cb.values()),sum(rb.values()))))
    r='w1 w2 w3 w4 w5'.split();c=['w1 w2 w6 w7 w8'.split(),'w1 w3 w8 w9 w5'.split()]
    matches=[lcs(r,x) for x in c];union=sorted(set(i for m in matches for i,j in m['matches']))
    R['rouge_counts_and_order']={**origin('Lin2004 pp3–5 original word-order and union-LCS examples; beta=1.'),'reference':ref,'rows':rs,'union_example':dict(reference=r,candidate_sentences=c,individual_lcs=matches,reference_positions=union,matched_count=len(union),metrics=prf(len(union),sum(map(len,c)),len(r))),'duplicate_example':ngram_score('a a a b'.split(),'a a c'.split())}
    candidate='a b c'.split();refs=['a b c'.split(),'a b d'.split(),'a e f g'.split()]
    scores=[ngram_score(candidate,r) for r in refs];vals=[r['f'] for r in scores]
    jk=[max(vals[j] for j in range(len(vals)) if j!=i) for i in range(len(vals))]
    R['multiple_references']={**origin('Custom inputs compare explicit mean, best score and Lin2004 p2 leave-one-reference-out best-score average.'),'inputs':dict(candidate=candidate,references=refs),'pair_scores':scores,'mean_f':float(np.mean(vals)),'maximum_f':max(vals),'jackknife_values':jk,'jackknife_mean':float(np.mean(jk)),'pooled_counts':prf(sum(r['overlap'] for r in scores),len(candidate)*len(refs),sum(map(len,refs)))}
    table=np.array([[.3839,.3966,.4117,.4315,.4363,.4406],[.1438,.1777,.1761,.2162,.2329,.2208],[.3732,.3983,.4057,.4229,.4285,.4333],[.5134,.5484,.5372,.5624,.5628,.5657],[.3114,.3380,.3354,.3500,.3688,.3627],[.5102,.5445,.5335,.5577,.5591,.5616]])
    R['original_experiment_table']={**origin('Shiang2013 p4 Table1 all36values; coursep39–43 rounded four-column view.'),'columns':['longest','MMR','binary','structured','hidden_no_inclusion','hidden_all'],'rows':['10% R1','10% R2','10% RL','30% R1','30% R2','30% RL'],'values':table,'rounded_course_view':np.round(table[:,[1,2,3,5]],2),'hidden_minus_structured':table[:,5]-table[:,3],'inclusion_effect':table[:,5]-table[:,4],'absolute_percentage_point_gains':100*(table[:,5]-table[:,3]),'relative_gains':(table[:,5]-table[:,3])/table[:,3]}
    docs=make_documents()[:3]
    R['convex_structured_svm']={**origin('Custom three-document corpus; exact all-constraint QP,C/n, source lecturep22 and2012p2.'),'documents':docs,'training':train_latent(docs,C=cfg['C'],latent=False,max_rounds=1)}
    initial=[.2,-.1,.2,.1,.1,-.05,.1,0.]
    R['latent_structured_svm']={**origin('Same custom three documents; exact latent-gold inference and exact all-constraint QP followinglecturep32–36.8weights,all88statesperdoc.'),'documents':docs,'training':train_latent(docs,C=cfg['C'],initial=initial,max_rounds=cfg['cccp_rounds'],latent=True),'alternative_initial':train_latent(docs,C=cfg['C'],initial=[0,0,0,-1,-1,1,0,0],max_rounds=cfg['cccp_rounds'],latent=True)}
    return dict(config=cfg,groups=R)

if __name__=='__main__':
    D=make_documents();write_json(ROOT/'data.json',{'origin':'Twelve explicitly constructed English teaching documents with specified features and reference masks. No original-corpus experimental claims.','documents':D})
    R=evaluate();write_json(ROOT/'results.json',R)
    print(json.dumps({'groups':len(R['groups']),'C':R['config']['C'],'convex':plain(R['groups']['convex_structured_svm']['training']['final']),'latent':plain(R['groups']['latent_structured_svm']['training']['final']),'latent_rounds':R['groups']['latent_structured_svm']['training']['rounds']},ensure_ascii=False))
