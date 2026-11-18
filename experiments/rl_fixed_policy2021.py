"""Exact return distributions for the fixed-policy classroom question."""
from pathlib import Path
import json, math, io, contextlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/rl_fixed_policy2021'
FIG=ROOT/'assets/experiments/rl-fixed-policy2021'
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
def statistics(values, probabilities):
    values=np.asarray(values,dtype=float)
    probabilities=np.asarray(probabilities,dtype=float)
    mean=float(np.dot(values,probabilities))
    second=float(np.dot(values*values,probabilities))
    variance=float(np.dot((values-mean)**2,probabilities))
    return dict(values=values.tolist(),probabilities=probabilities.tolist(),mean=mean,
                second_moment=second,variance=variance,std=math.sqrt(variance))
p,q=.4,.6
action_probabilities=[1-p,p*(1-q),p*q]
conditional_means=[1.,0.,5.]
deterministic=statistics(conditional_means,action_probabilities)
noisy=statistics([0.,1.,10.],[p*(1-q)+p*q*.5,1-p,p*q*.5])
between_actions=statistics(conditional_means,action_probabilities)['variance']
within_actions=float(np.dot(action_probabilities,[0.,0.,25.]))
rows=[]
for n in [1,10,100,1000]:
    rows.append({'episodes':n,'deterministic_standard_error':math.sqrt(deterministic['variance']/n),
                 'noisy_standard_error':math.sqrt(noisy['variance']/n)})
result={'origin':'Exact constructed example extending reinforcement-basics two-step game; policy fixed and episodes independent.',
'versions':{'numpy':np.__version__,'matplotlib':matplotlib.__version__},
'p_prepare':p,'q_shoot':q,'action_paths':['take1','prepare-rest','prepare-shoot'],
'action_path_probabilities':action_probabilities,'conditional_mean_returns':conditional_means,
'fixed_environment':deterministic,'noisy_terminal_reward':noisy,
'variance_decomposition':{'action_choice':between_actions,'terminal_environment':within_actions,
'total':between_actions+within_actions},
'standard_error_of_mean':rows}
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
plt.rcParams.update({'font.family':'Microsoft JhengHei','axes.unicode_minus':False,'font.size':12,'figure.dpi':140})
fig,ax=plt.subplots(1,2,figsize=(12.5,5.2))
returns=[0,1,5,10]
fixed_probs=[p*(1-q),1-p,p*q,0]
noisy_probs=[p*(1-q)+p*q*.5,1-p,0,p*q*.5]
x=np.arange(4);w=.35
for offset,probs,color,label in [(-w/2,fixed_probs,'#357cad','射擊固定得 5 分'),(w/2,noisy_probs,'#bd632f','射擊各半機率得 0 或 10 分')]:
    bars=ax[0].bar(x+offset,probs,width=w,color=color,label=label)
    for b,v in zip(bars,probs):
        if v:ax[0].text(b.get_x()+b.get_width()/2,v+.012,f'{v:.2f}',ha='center',fontsize=11)
ax[0].set(xticks=x,xticklabels=returns,xlabel='一局的回報',ylabel='機率',ylim=(0,.76),
title='平均回報同為 1.8，分布卻不同')
ax[0].legend(fontsize=10,loc='upper right')
ax[0].grid(axis='y',alpha=.2)
for key,col,label in [('deterministic_standard_error','#357cad','固定環境：Var(R) = 3.36'),
                      ('noisy_standard_error','#bd632f','隨機環境：Var(R) = 9.36')]:
    ax[1].plot([r['episodes'] for r in rows],[r[key] for r in rows],'o-',color=col,label=label)
ax[1].set(xscale='log',xlabel='獨立評估的局數 N',ylabel='平均回報的標準誤',
          title='平均值的晃動隨 1 / √N 下降',xticks=[1,10,100,1000],xticklabels=['1','10','100','1000'])
ax[1].legend(fontsize=10)
ax[1].grid(alpha=.2)
fig.suptitle('模型固定，抽樣與環境仍會讓每局成績改變',fontsize=18)
fig.tight_layout()
fig.savefig(FIG/'return_variance.png',bbox_inches='tight')
plt.close(fig)
cells=[]
def md(t):cells.append({'cell_type':'markdown','metadata':{},'source':t.splitlines(keepends=True)})
def code(t):cells.append({'cell_type':'code','metadata':{},'source':t.splitlines(keepends=True),'execution_count':None,'outputs':[]})
md('# 模型固定後，評估分數為什麼還會變？\n\n沿用講義的兩步遊戲：第一步直接領 1 分，或先準備；第二步休息或射擊。把 p、q 固定，列出完整回報分布。\n\n來源：[2021 中文課堂問答 32:57](https://www.youtube.com/watch?v=XWukX-ayIrs&t=1977s)。以下數值例子延伸本站 reinforcement-basics 的兩步遊戲。')
code("import numpy as np\nimport math\nprint('NumPy', np.__version__)\np, q = 0.4, 0.6\npath_prob = np.array([1-p, p*(1-q), p*q])\nprint('三條動作路徑機率', path_prob)")
md('## 1. 環境固定：射擊總是得 5 分\n\n每個路徑的結果固定，差異來自策略抽到哪條路徑。')
code("def stats(values, probs):\n    values, probs = np.asarray(values), np.asarray(probs)\n    mean = float(np.dot(values, probs))\n    var = float(np.dot((values-mean)**2, probs))\n    return mean, var\nfixed_mean, fixed_var = stats([1., 0., 5.], path_prob)\nprint('平均', fixed_mean, '| 變異數', fixed_var)")
md('## 2. 射擊結果加入隨機性\n\n射擊改成各有一半機率得 0 分、10 分。射擊的平均仍是 5 分，但條件變異數變成 25。')
code("noisy_prob = np.array([p*(1-q)+p*q/2, 1-p, p*q/2])\nnoisy_mean, noisy_var = stats([0., 1., 10.], noisy_prob)\nprint('回報0、1、10的機率', noisy_prob)\nprint('平均', noisy_mean, '| 變異數', noisy_var)")
md('## 3. 把兩個來源加起來\n\n先固定動作路徑，看環境會造成多少變化，再依路徑機率平均。')
code("action_variance = fixed_var\nenvironment_variance = float(np.dot(path_prob, [0., 0., 25.]))\nprint('動作路徑造成', action_variance)\nprint('環境造成', environment_variance)\nprint('合計', action_variance+environment_variance)")
md('## 4. 多跑幾局，平均分數會穩定多少？\n\n每局從相同規則重新開始、獨立抽樣時，平均回報的標準誤為 sqrt(Var(R)/N)。改 N 看看；回頭改 p 或 q，就會連平均回報一起改變。')
code("for n in [1, 10, 100, 1000]:\n    print(n, '局 | 固定環境', round(math.sqrt(fixed_var/n), 6),\n          '| 隨機環境', round(math.sqrt(noisy_var/n), 6))")
namespace={}
execution=0
for c in cells:
    if c['cell_type']!='code':continue
    execution+=1
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(''.join(c['source']),f'cell{execution}','exec'),namespace)
    c['execution_count']=execution
    c['outputs']=[{'output_type':'stream','name':'stdout','text':capture.getvalue().splitlines(keepends=True)}]
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
nbpath=ROOT/'experiments/rl_fixed_policy2021_follow_along.ipynb'
nbpath.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'results':str((OUT/'results.json').relative_to(ROOT)),'figure':str((FIG/'return_variance.png').relative_to(ROOT)),
'fixed_mean':deterministic['mean'],'fixed_var':deterministic['variance'],
'noisy_mean':noisy['mean'],'noisy_var':noisy['variance'],'variance_components':[between_actions,within_actions],
'notebook':str(nbpath.relative_to(ROOT)),'notebook_code_cells_executed':execution,'standard_error':rows},ensure_ascii=False))
