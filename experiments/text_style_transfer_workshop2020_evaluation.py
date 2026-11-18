"""Re-score the saved Yelp outputs supplied with the 2020 course repository.
No generator training is performed here. Uses the supplied fastText classifier,
NLTK sentence BLEU-4 without smoothing, and KenLM when its Python binding exists.
"""
from pathlib import Path
import json, math, warnings, importlib.util
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
import fasttext

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'sources/code/dlhlp2020-hw5-text-style-transfer'
OUT=ROOT/'experiments/output/text-style-transfer-workshop-2020'

def normalize(text):
    return word_tokenize(text.lower().strip())

def make_figure(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    methods=['copy','ours_cond','ours_multi'];xx=np.arange(3)
    names=['Copy','Conditional','Multiclass']
    for off,key,label in [(-.18,'self_bleu','Self BLEU'),(.18,'ref_bleu','Reference BLEU')]:
        values=[report['methods'][m]['all'][key] for m in methods]
        bars=axes[0].bar(xx+off,values,.36,label=label)
        axes[0].bar_label(bars,fmt='%.2f',padding=3)
    for off,key,label in [(-.18,'mean','Mean sentence BLEU-4'),(.18,'corpus','Corpus BLEU-4')]:
        values=[report['methods'][m]['all']['ref_bleu'] if key=='mean' else report['methods'][m]['corpus_ref_bleu_for_comparison'] for m in methods]
        bars=axes[1].bar(xx+off,values,.36,label=label)
        axes[1].bar_label(bars,fmt='%.2f',padding=3)
    for ax in axes:
        ax.set(xticks=xx,xticklabels=names,ylabel='BLEU × 100')
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14))
    axes[0].set_title('Same 1,000 saved Yelp outputs');axes[0].set_ylim(0,115)
    axes[1].set_title('Reference and outputs held fixed');axes[1].set_ylim(0,38)
    fig.tight_layout()
    target=ROOT/'assets/diagrams/text-style-transfer-workshop-2020/09-original-yelp-bleu.png'
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=145,bbox_inches='tight');plt.close(fig)
    return target.relative_to(ROOT).as_posix()

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    classifier=None; classifier_status='loaded'
    try:
        classifier=fasttext.load_model(str((SOURCE/'evaluator/acc_yelp.bin').relative_to(ROOT)))
    except ValueError as e:
        classifier_status=str(e)
    origins=[];refs=[]
    for style,tag in [(0,'neg'),(1,'pos')]:
        xs=(SOURCE/'data/yelp'/f'test.{tag}').read_text(encoding='utf-8').splitlines()
        rs=(SOURCE/'evaluator'/f'yelp.refs.{style}').read_text(encoding='utf-8').splitlines()
        assert len(xs)==len(rs)==500
        origins+=xs;refs+=rs
    sources_tokens=[normalize(s) for s in origins];refs_tokens=[normalize(s) for s in refs]
    lm=None
    if importlib.util.find_spec('kenlm'):
        import kenlm
        lm=kenlm.Model(str((SOURCE/'evaluator/ppl_yelp.binary').relative_to(ROOT)))
    report=dict(source='saved output files in the official assignment repository',n=1000,
                classifier='supplied evaluator/acc_yelp.bin',classifier_status=classifier_status,nltk_version=nltk.__version__,
                tokenization='NLTK word_tokenize(lower().strip())',bleu='mean unsmoothed sentence BLEU-4 × 100',
                kenlm_available=lm is not None,kenlm_file_bytes=(SOURCE/'evaluator/ppl_yelp.binary').stat().st_size,
                ppl_denominator='word count excluding EOS; KenLM default score includes EOS',methods={})
    details=[]
    for method in ['copy','ours_cond','ours_multi']:
        outputs=origins.copy() if method=='copy' else sum([
            (SOURCE/'outputs/yelp'/f'output.{s}.{method}').read_text(encoding='utf-8').splitlines() for s in [0,1]],[])
        assert len(outputs)==1000
        tokens=[normalize(s) for s in outputs];texts=[' '.join(t) for t in tokens]
        # fastText 0.9 returns (labels, probabilities); the course pinned version 0.8.
        labels,probs=classifier.predict(texts,k=1) if classifier else (None,None)
        rows=[]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            for i,(text,t) in enumerate(zip(outputs,tokens)):
                predicted=int('pos' in labels[i][0]) if labels is not None else None;origin_style=int(i>=500)
                row=dict(index=i,source_style=origin_style,source=origins[i],reference=refs[i],output=text,
                    predicted_style=predicted,style_correct=(bool(t) and predicted!=origin_style) if predicted is not None else None,
                    classifier_probability=float(probs[i][0]) if probs is not None else None,word_count=len(t),
                    self_bleu=100*sentence_bleu([sources_tokens[i]],t),
                    ref_bleu=100*sentence_bleu([refs_tokens[i]],t),
                    lm_log10=None if lm is None else float(lm.score(texts[i])))
                rows.append(row)
        metrics={}
        for name,selected in [('neg_to_pos',rows[:500]),('pos_to_neg',rows[500:]),('all',rows)]:
            metrics[name]=dict(n=len(selected),accuracy=sum(r['style_correct'] for r in selected)/len(selected) if classifier else None,
                self_bleu=sum(r['self_bleu'] for r in selected)/len(selected),
                ref_bleu=sum(r['ref_bleu'] for r in selected)/len(selected),
                ppl=None if lm is None else 10**(-sum(r['lm_log10'] for r in selected)/sum(r['word_count'] for r in selected)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            metrics['corpus_ref_bleu_for_comparison']=100*corpus_bleu([[r] for r in refs_tokens],tokens)
        report['methods'][method]=metrics
        for row in rows: row['method']=method
        details.extend(rows)
    # Deliberately short sentences expose unsmoothed BLEU-4's exact-match behavior.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        report['short_sentence_examples']=[
            dict(reference=s,hypothesis=s,sentence_bleu4=100*sentence_bleu([s.split()],s.split()))
            for s in ['great food','the food is great .']]
    (OUT/'original-output-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'original-output-evaluation-rows.json').write_text(json.dumps(details,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    make_figure(report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report

if __name__=='__main__': run()
