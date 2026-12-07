"""Tables and figures for the accompanying NLP exercises."""
from pathlib import Path
import html,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,HTML

def show(value,title=''):
    if title:display(HTML('<h4>'+html.escape(title)+'</h4>'))
    if isinstance(value,dict):
        simple={k:v for k,v in value.items() if not isinstance(v,(dict,list))}
        if simple:display(pd.DataFrame(list(simple.items()),columns=['quantity','value']))
        for k,v in value.items():
            if isinstance(v,(dict,list)):show(v,k)
    elif isinstance(value,list):
        if not value:display(HTML('<p>[]</p>'))
        elif all(isinstance(x,dict) and all(not isinstance(y,(dict,list)) for y in x.values()) for x in value):
            display(pd.DataFrame(value))
        elif all(not isinstance(x,dict) for x in value):display(pd.DataFrame(value))
        else:
            for i,x in enumerate(value):show(x,f'item {i+1}')
    else:display(value)

def save_figure(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white')
    display(fig);plt.close(fig)

def plot_a_fixed(fixed,path):
    fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    a=fixed['A02']['relaxations'];x=np.arange(len(a));values=np.array([v['probabilities'] for v in a])
    for j in range(values.shape[1]):axs[0].plot(x,values[:,j],marker='o',label=f'Token {j}')
    axs[0].set(xticks=x,xticklabels=[str(v['temperature']) for v in a],xlabel='Temperature (fixed noise)',ylabel='Soft weight',ylim=(-.03,1.03),title='Gumbel-softmax weights');axs[0].legend()
    a=fixed['A12'];cal=a['calibration']
    axs[1].plot([v['threshold'] for v in cal],[v['fpr'] for v in cal],marker='o')
    axs[1].axvline(a['selected_gamma'],color='#b14632',linestyle='--',label='Selected gamma')
    axs[1].set(xlabel='Gamma',ylabel='Clean validation false-positive rate',ylim=(-.03,1.03),title='Strict rule: drop > gamma');axs[1].legend()
    save_figure(fig,path)

def plot_a_training(training,path,label=0):
    gold_label=label
    trace=training['trace'];x=np.arange(1,len(trace)+1)
    fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    for key,label in [('victim_after','Fixed victim C'),('defender_after','Defender C*')]:
        axs[0].plot(x,[v[key]['probabilities'][gold_label] for v in trace],label=label)
    axs[0].set(xlabel='Update',ylabel='Gold-class probability (soft input)',ylim=(-.03,1.03),title='Alternating training');axs[0].legend()
    w=np.array([v['victim_after']['soft_tokens'] for v in trace])
    for j in range(w.shape[1]):axs[1].plot(x,w[:,j],label=f'Candidate {j}')
    axs[1].set(xlabel='Update',ylabel='Soft token weight',ylim=(-.03,1.03),title='Generator mixture');axs[1].legend()
    save_figure(fig,path)

def plot_b_distillation(training,path):
    d=training['distillation'];fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    t=d['nasty_teacher']['trace'];x=[v['step'] for v in t]
    for key,label in [('mean_ce','Mean CE'),('mean_kl','Mean KL'),('objective','Combined objective')]:
        axs[0,0].plot(x,[v['after'][key] for v in t],label=label)
    axs[0,0].set(xlabel='Teacher update',ylabel='Objective component',title='Nasty teacher');axs[0,0].legend()
    for name,v in d['students'].items():
        x=[p['step'] for p in v['trace']];loss=[p['after']['objective'] for p in v['trace']]
        ax=axs[0,1] if name.startswith('soft') else axs[1,0]
        ax.plot(x,loss,label=name)
        axs[1,1].plot(x,[p['after']['accuracy'] for p in v['trace']],label=name,linestyle='--' if name.endswith('nasty') else '-')
    axs[0,1].set(xlabel='Student update',ylabel='Temperature squared x mean KL',title='Soft-target students');axs[0,1].legend()
    axs[1,0].set(xlabel='Student update',ylabel='Mean cross-entropy',title='Hard-target students');axs[1,0].legend()
    axs[1,1].set(xlabel='Student update',ylabel='Accuracy',ylim=(-.03,1.03),title='Nine-point classification');axs[1,1].legend()
    save_figure(fig,path)

def plot_b_backdoor(training,path):
    d=training['backdoor'];fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    for name,v in d.items():
        x=[p['step'] for p in v['trace']]
        axs[0].plot(x,[p['objective'] for p in v['trace']],label=name)
        axs[1].plot(x,[p['after']['targeted_asr'] for p in v['trace']],label=name)
    axs[0].set(xlabel='Update within stage',ylabel='Stage objective',title='Clean / poisoned / fine-tuning');axs[0].legend(fontsize=8)
    axs[1].set(xlabel='Update within stage',ylabel='Targeted ASR (non-target rows)',ylim=(-.03,1.03),title='Trigger response by stage');axs[1].legend(fontsize=8)
    save_figure(fig,path)

def plot_b_onion(fixed,path):
    data=fixed['B09']['rows'];fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
    vals=[v['lecture_difference'] for v in data];labels=['Remove recommend','Remove single mn','Remove one of three mn']
    bars=ax.bar(labels,vals,color=['#477996' if not v['remove'] else '#b14632' for v in data])
    threshold=-data[0]['equivalent_positive_threshold'];ax.axhline(threshold,color='black',linestyle='--',label=f'Deletion threshold {threshold:g}')
    for b,v in zip(bars,vals):ax.annotate(f'{v:g}',(b.get_x()+b.get_width()/2,v),xytext=(0,5 if v>=0 else -15),textcoords='offset points',ha='center')
    ax.set(ylabel='PPL after deletion - original PPL',title='ONION: each deletion starts from its original sentence');ax.legend()
    save_figure(fig,path)
