from pathlib import Path
import csv,json,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from summarization_examples import plain,cluster_features
BLUE='#276FBF';GREEN='#18866B';ORANGE='#D87813';RED='#B74849';GRAY='#718096'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                     'figure.dpi':150,'savefig.dpi':150,'axes.spines.top':False,'axes.spines.right':False})

def csv_values(value,path=''):
    if isinstance(value,dict):
        for k,v in value.items():yield from csv_values(v,(path+'.'+str(k)).lstrip('.'))
    elif isinstance(value,(list,tuple,np.ndarray)):
        for i,v in enumerate(value):yield from csv_values(v,f'{path}[{i}]')
    else:yield {'path':path,'value':plain(value),'type':type(plain(value)).__name__}
def export_all(R,T,out):
    out=Path(out);d=out/'csv';d.mkdir(parents=True,exist_ok=True);manifest=[]
    for k,g in R['groups'].items():
        df=pd.DataFrame(csv_values(g));name='example-'+k+'.csv';df.to_csv(d/name,index=False,encoding='utf-8-sig');manifest.append(dict(file=str(d/name),rows=len(df)))
    for t in T['trials']:
        df=pd.DataFrame(csv_values(t));name='training-'+t['id']+'.csv';df.to_csv(d/name,index=False,encoding='utf-8-sig');manifest.append(dict(file=str(d/name),rows=len(df)))
    for t in T['finals']:
        df=pd.DataFrame(csv_values(t));name='refit-'+t['method']+'.csv';df.to_csv(d/name,index=False,encoding='utf-8-sig');manifest.append(dict(file=str(d/name),rows=len(df)))
    df=pd.DataFrame(csv_values(T['documents']));df.to_csv(d/'documents.csv',index=False,encoding='utf-8-sig');manifest.append(dict(file=str(d/'documents.csv'),rows=len(df)))
    (out/'csv-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
def Hlabel(H):
    return ' | '.join(f'[{a},{b})' for a,b in H)
def maskstr(s):return ''.join(map(str,s))
def feature_rows(R):
    g=R['groups']['joint_linear_score']
    names=['salience','position','negative pair sum','all-selected','none-selected','selected neighbours','within-cluster cos','document cos']
    return pd.DataFrame({'feature':names,'phi':g['phi'],'weight':g['inputs']['weights'],'contribution':g['coordinate_contributions']})
def candidate_table(t,doc=0,w=None):
    w=np.array(t['weights'] if w is None else w);rows=[]
    for i,r in enumerate(t['candidates'][doc]):
        rows.append(dict(index=i,mask=maskstr(r['mask']),partition=Hlabel(r['partition']) if r['partition'] is not None else '',
                         phi=json.dumps(plain(r['phi'])),loss=r['loss'],score=float(np.array(r['phi'])@w),gold=r['gold']))
    return pd.DataFrame(rows)
def qp_table(q):
    return pd.DataFrame({'owner':q['constraint_owners'],'loss':q['constraint_losses'],'slack':q['constraint_slacks'],'alpha':q['multipliers']})
def trial_table(T):
    return pd.DataFrame([{'trial':t['id'],'train_R1F':t['train']['mean_rouge1'],'validation_R1F':t['validation']['mean_rouge1'],
                          'train_exact':t['train']['exact_masks'],'validation_exact':t['validation']['exact_masks'],
                          'rounds':t['fit'].get('rounds',t['fit'].get('steps')),'seconds':t['fit_seconds']} for t in T['trials']])
def cccp_table(t):
    return pd.DataFrame([{'round':x['round'],'J_before':x['latent_before']['objective'],'Q_after':x['upper_bound_after'],
                          'J_after':x['latent_after']['objective'],'dual':x['qp']['dual_objective'],'gap':x['qp']['duality_gap'],
                          'stationarity':x['qp']['kkt_stationarity_residual'],
                          'gold_indices_before':json.dumps(x['latent_before']['gold_indices']),
                          'gold_indices_after':json.dumps(x['latent_after']['gold_indices'])} for x in t['trace']])
def figures(R,T,out,only=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);G=R['groups'];manifest=[]
    def save(fig,name,title,groups):
        if only is not None and name not in only:
            plt.close(fig);return
        fig.canvas.draw();fig.savefig(out/name,bbox_inches='tight',facecolor='white');plt.close(fig)
        from PIL import Image
        w,h=Image.open(out/name).size
        manifest.append(dict(filename=name,title=title,groups=groups,width=w,height=h,path=str(out/name)))
    g=G['mmr_selection'];fig,axs=plt.subplots(1,len(g['mmr']['trace']),figsize=(11,3.5),squeeze=False,layout='constrained')
    lim=max(r['score'] for step in g['mmr']['trace'] for r in step['candidates'])
    low=min(0,min(r['score'] for step in g['mmr']['trace'] for r in step['candidates']))
    for ax,step in zip(axs[0],g['mmr']['trace']):
        ids=[r['candidate'] for r in step['candidates']];ys=[r['score'] for r in step['candidates']]
        ax.bar(ids,ys,color=[GREEN if i==step['winner'] else BLUE for i in ids])
        for i,y in zip(ids,ys):ax.text(i,y+(.02 if y>=0 else -.02),f'{y:.3f}',ha='center',va='bottom' if y>=0 else 'top',fontsize=9)
        ax.set(title=f"Selected before: {step['selected_before']}",xticks=range(5),xlabel='Zero-based sentence index',ylim=(low-.08,lim+.13))
        ax.axhline(0,color=GRAY,lw=.7)
    axs[0][0].set_ylabel('MMR score')
    save(fig,'01-mmr-rounds.png','MMR recomputes each candidate score',['mmr_selection'])
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,k in zip(axs,['original_knapsack','redundancy_breaks_dp']):
        g=G[k];ys=[g['greedy']['final']['score'],g['dp']['best']['score'],g['exact']['best']['score'],g['ilp']['score']]
        ax.bar(['Greedy','Prefix DP','Enumeration','ILP'],ys,color=[ORANGE,BLUE,GREEN,GREEN]);ax.set_ylim(0,max(ys)*1.22)
        for i,y in enumerate(ys):ax.text(i,y+.08,f'{y:g}',ha='center')
        ax.set(title='Length constraint, zero redundancy' if k=='original_knapsack' else 'Pair redundancy changes the best prefix',ylabel='Summary score')
        ax.tick_params(axis='x',rotation=15)
    save(fig,'02-inference-counterexamples.png','Inference methods on two finite examples',['original_knapsack','redundancy_breaks_dp'])
    f=feature_rows(R);fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');ys=np.arange(len(f));v=f['contribution'].to_numpy()
    ax.barh(ys,v,color=[BLUE,BLUE,ORANGE,GREEN,GREEN,GREEN,RED,RED]);ax.set(yticks=ys,yticklabels=f['feature'],xlabel='Weight × feature',title=f"Joint score = {G['joint_linear_score']['score']:.6f}")
    ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=.8)
    for y,x in zip(ys,v):ax.text(x+(.015 if x>=0 else -.015),y,f'{0. if abs(x)<.0000005 else x:.6f}',va='center',ha='left' if x>=0 else 'right',fontsize=9)
    ax.margins(x=.22)
    save(fig,'03-joint-feature-contributions.png','Every coordinate contributes to one score',['joint_linear_score'])
    g=G['lecture_purity'];bits=g['inputs']['bits'];Hs=g['inputs']['source_partitions']+[[[i,i+1] for i in range(len(bits))]]
    fig,ax=plt.subplots(figsize=(9,4.1),layout='constrained')
    for row,H in enumerate(Hs):
        y=2-row
        for i,v in enumerate(bits):
            ax.add_patch(Rectangle((i,y-.28),.9,.56,facecolor=GREEN if v else '#E2E8F0',edgecolor='white'));ax.text(i+.45,y,str(v),ha='center',va='center',color='white' if v else '#182A35')
        for b,e in H:ax.add_patch(Rectangle((b-.03,y-.34),e-b-.04,.68,fill=False,edgecolor='#182A35',lw=1.5))
        score=cluster_features(bits,H,[[1.,0.]]*len(bits))['purity_sum']
        ax.text(len(bits)+.1,y,f'Sum = {score:.6f}',va='center')
    ax.set(xlim=(-.2,len(bits)+2),ylim=(-.7,2.7),yticks=[2,1,0],yticklabels=['Source partition A','Source partition B','All singletons'],xticks=np.arange(len(bits))+.45,xticklabels=range(len(bits)),xlabel='Zero-based utterance index',title='Purity measures selected/unselected composition')
    for s in ax.spines.values():s.set_visible(False)
    save(fig,'04-purity-partitions.png','The same selected sentences under different boundaries',['lecture_purity'])
    g=G['paper_inclusion_features'];mat=np.array([r['features']['inclusion_sum'] for r in g['rows']])
    fig,ax=plt.subplots(figsize=(7.3,3.6),layout='constrained');im=ax.imshow(mat,cmap='YlGnBu',vmin=0,vmax=max(1,mat.max()),aspect='auto')
    for ij in np.ndindex(mat.shape):ax.text(ij[1],ij[0],str(mat[ij]),ha='center',va='center',color='white' if mat[ij]>mat.max()/2 else 'black')
    ax.set(xticks=range(3),xticklabels=['All selected','None selected','Selected with a\nselected neighbour'],yticks=range(len(mat)),yticklabels=[maskstr(r['bits']) for r in g['rows']],title='The third feature counts utterances, not edges');fig.colorbar(im,ax=ax,label='Count')
    save(fig,'05-inclusion-counts.png','Three inclusion features of the 2013 model',['paper_inclusion_features'])
    g=G['source_latent_score_tables'];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    source_scores=[r['score'] for key in ['page31','page35'] for r in g[key]]
    source_pad=.08*(max(source_scores)-min(source_scores))
    source_xlim=(min(source_scores)-source_pad,max(source_scores)+source_pad)
    for ax,key in zip(axs,['page31','page35']):
        rows=g[key];ys=[r['score'] for r in rows];labels=[(maskstr(r['mask'])+'  ' if 'mask'in r else '')+Hlabel(r['partition']) for r in rows]
        ax.barh(range(len(rows)),ys,color=[GREEN if y==max(ys) else BLUE for y in ys]);ax.set(yticks=range(len(rows)),yticklabels=labels,xlabel='Supplied source score',title='Source p31: joint inference' if key=='page31' else 'Source p35: gold mask 110');ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=.8);ax.set_xlim(source_xlim)
    save(fig,'06-original-latent-scores.png','The two original score examples use different gold masks and row orders',['source_latent_score_tables'])
    g=G['rouge_counts_and_order'];fig,ax=plt.subplots(figsize=(9,4),layout='constrained');x=np.arange(3);labels=['R1 F1','R2 F1','LCS F1','Skip-bigram F1']
    for j,k in enumerate(['rouge1','rouge2','rougeL','skip_bigram']):
        ys=[r[k]['f'] for r in g['rows']];ax.bar(x+(j-1.5)*.18,ys,.18,label=labels[j])
    ax.set(xticks=x,xticklabels=['police kill the gunman','the gunman kill police','the gunman police killed'],ylim=(0,1.15),ylabel='Score',title='Reference: police killed the gunman');ax.legend(ncols=4,loc='upper center',bbox_to_anchor=(.5,-.15),fontsize=9)
    save(fig,'07-rouge-word-order.png','Word overlap and sequence overlap answer different questions',['rouge_counts_and_order'])
    g=G['rouge_counts_and_order'];row=g['rows'][1];mat=np.array(row['lcs']['table']);fig,ax=plt.subplots(figsize=(6.4,5),layout='constrained')
    im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(1,mat.max()))
    for ij in np.ndindex(mat.shape):ax.text(ij[1],ij[0],str(mat[ij]),ha='center',va='center',color='white' if mat[ij]>mat.max()/2 else 'black')
    ax.set(xticks=range(mat.shape[1]),xticklabels=['empty']+g['reference'],yticks=range(mat.shape[0]),yticklabels=['empty']+row['candidate'],xlabel='Reference prefix',ylabel='Candidate prefix',title=f"Longest common subsequence length = {row['lcs']['length']}")
    fig.colorbar(im,ax=ax,label='LCS length')
    save(fig,'08-lcs-table.png','All prefix states in the LCS calculation',['rouge_counts_and_order'])
    t=G['convex_structured_svm']['training'];q=t['trace'][-1]['qp'];mat=np.array(q['constraint_slacks']).reshape(3,-1)
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.9),gridspec_kw={'width_ratios':[2.4,1]},layout='constrained');im=axs[0].imshow(mat,cmap='YlGnBu',vmin=0,vmax=max(1e-8,mat.max()),aspect='auto')
    for ij in np.ndindex(mat.shape):axs[0].text(ij[1],ij[0],f'{max(mat[ij],0):.2f}',ha='center',va='center',fontsize=8,color='white' if mat[ij]>.5*mat.max() else 'black')
    axs[0].set(xticks=range(mat.shape[1]),yticks=range(3),xlabel='Candidate index',ylabel='Document index',title='Constraint residual: D w + xi - loss')
    axs[1].bar(['salience','position','redundancy'],q['weights'],color=[BLUE,BLUE,ORANGE]);axs[1].tick_params(axis='x',rotation=25);axs[1].set_title(f"QP objective {q['objective']:.6f}");fig.colorbar(im,ax=axs[0],label='Residual')
    save(fig,'09-structured-qp.png','All constraints and the learned weights',['convex_structured_svm'])
    g=G['latent_structured_svm'];ts=[g['training'],g['alternative_initial']];fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    reg=[t['final']['regularizer'] for t in ts];loss=[t['final']['objective']-t['final']['regularizer'] for t in ts]
    axs[0].bar(['Initial A','Initial B'],reg,label='Regularizer',color=BLUE);axs[0].bar(['Initial A','Initial B'],loss,bottom=reg,label='C × mean hinge',color=ORANGE);axs[0].set(ylabel='Final objective',title='Fixed three-document example');axs[0].legend()
    mat=np.array([t['weights'] for t in ts]);v=max(abs(mat).max(),1e-8);im=axs[1].imshow(mat,cmap='coolwarm',vmin=-v,vmax=v,aspect='auto');axs[1].set(xticks=range(8),yticks=[0,1],yticklabels=['Initial A','Initial B'],xlabel='Weight coordinate',title='Two resulting parameter vectors');fig.colorbar(im,ax=axs[1])
    save(fig,'10-latent-initializations.png','Compare the two initializations',['latent_structured_svm'])
    g=G['original_experiment_table'];mat=np.array(g['values']);fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');im=ax.imshow(mat,cmap='YlGnBu',vmin=0,vmax=.6,aspect='auto')
    for ij in np.ndindex(mat.shape):ax.text(ij[1],ij[0],f'{mat[ij]:.4f}',ha='center',va='center',color='white' if mat[ij]>.38 else 'black')
    ax.set(xticks=range(6),xticklabels=['Longest','MMR','Binary','Structured','Hidden,\nno completeness','Hidden,\nall features'],yticks=range(6),yticklabels=g['rows'],title='Shiang et al. (2013), Table 1');fig.colorbar(im,ax=ax,label='ROUGE F score')
    save(fig,'11-original-results.png','All thirty-six original table values',['original_experiment_table'])
    fig,axs=plt.subplots(1,2,figsize=(10,4.1),gridspec_kw={'width_ratios':[1,1.7]},layout='constrained');b=T['trials'][0]['fit'];axs[0].plot([x['step'] for x in b['trace']],[x['loss'] for x in b['trace']],color=BLUE)
    axs[0].set(xlabel='Full-batch update',ylabel='Mean BCE + L2',title='Sentence classifier')
    tab=trial_table(T);axs[1].barh(range(len(tab)),tab['validation_R1F'],color=[GRAY if t['method']=='binary_rank' else BLUE if t['method']=='structured' else GREEN for t in T['trials']]);axs[1].set(yticks=range(len(tab)),yticklabels=tab['trial'],xlim=(0,1.05),xlabel='Mean validation ROUGE-1 F1',title='Two validation documents');axs[1].invert_yaxis()
    save(fig,'12-training-and-selection.png','Train the candidates, then choose on validation',['training'])
    C=T['config']['C_values'][0];chosen=[t for t in T['trials'] if t['method']=='latent' and t['C']==C]
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    ymax=max([r['latent_before']['objective'] for t in chosen for r in t['fit']['trace']]+[r['upper_bound_after'] for t in chosen for r in t['fit']['trace']])
    xmax=max(r['round'] for t in chosen for r in t['fit']['trace'])
    for ax,t in zip(axs,chosen):
        tr=t['fit']['trace'];x=[0]+[r['round'] for r in tr];j=[tr[0]['latent_before']['objective']]+[r['latent_after']['objective'] for r in tr]
        ax.plot(x,j,'o-',label='Latent objective J',color=BLUE)
        ax.plot([r['round'] for r in tr],[r['upper_bound_after'] for r in tr],'s--',label='Frozen-H upper bound Q',color=ORANGE)
        ax.annotate(f'J {j[0]:.9g}',(0,j[0]),xytext=(5,8),textcoords='offset points',color=BLUE,fontsize=8.5,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=.5))
        for r in tr:
            xx=r['round'];align='right';offset=-5
            ax.annotate(f"J {r['latent_after']['objective']:.9g}",(xx,r['latent_after']['objective']),
                        xytext=(offset,9),textcoords='offset points',ha=align,color=BLUE,fontsize=8.5,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=.5))
            ax.annotate(f"Q {r['upper_bound_after']:.9g}",(xx,r['upper_bound_after']),
                        xytext=(offset,27),textcoords='offset points',ha=align,color=ORANGE,fontsize=8.5,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=.5))
        ax.set(xlabel='Completed QP round',ylabel='Objective',title=t['id'],xticks=range(xmax+1),
               xlim=(-.1,xmax+.28),ylim=(0,ymax*1.12))
        ax.legend(fontsize=9,loc='upper right')
    save(fig,'13-alternating-objective.png','Recompute gold partitions between convex subproblems',['training'])
    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');test=[d for d in T['documents'] if d['split']=='test']
    for j,(ax,d) in enumerate(zip(axs,test)):
        mat=np.array([d['gold']]+[t['test']['predictions'][j]['mask'] for t in T['finals']]);ax.imshow(mat,cmap='Greens',vmin=0,vmax=1,aspect='auto')
        for ij in np.ndindex(mat.shape):ax.text(ij[1],ij[0],str(mat[ij]),ha='center',va='center',color='white' if mat[ij] else 'black')
        ax.set(xticks=range(4),yticks=range(4),yticklabels=['Reference']+[t['method'] for t in T['finals']],xlabel='Zero-based sentence index',title=d['id'])
    save(fig,'14-heldout-summary-masks.png','Final refits predict the two held-out documents',['training'])
    if only is not None:
        previous=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        updated={x['filename']:x for x in previous}
        updated.update({x['filename']:x for x in manifest})
        manifest=[updated[k] for k in sorted(updated)]
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
