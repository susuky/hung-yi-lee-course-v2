"""Figures and an executed companion for the newly trained 60/16k Atari runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import nbformat as nbf
from core import ROOT,OUT
from envs import pg_preprocess,rally_returns

FIG=ROOT/"figures";FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
LABELS=["dqn-lr-3e-5","dqn-lr-3e-4","dqn-lr-3e-3","dqn-lr-3e-2"]
COLORS=["#296f85","#2d8c70","#bb7738","#975679"]
def get(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))
def save(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches="tight")
    plt.close(fig)
def figures():
    pg=get("pg-reinforce.json");dq=[get(x+".json") for x in LABELS]
    data=np.load(ROOT/"data/pong-episode.npz")
    before,current=data["rgb_frames"][:2]
    p,c=pg_preprocess(before),pg_preprocess(current)
    fig,ax=plt.subplots(1,4,figsize=(12,4.2),layout="constrained")
    for a,im,title,cmap in zip(ax,[before,current,c,c-p],["Previous RGB","Current RGB","Full-frame grayscale 80 x 80","Current - previous"],[None,None,"gray","coolwarm"]):
        a.imshow(im,cmap=cmap,interpolation="nearest");a.set_title(title,fontsize=10);a.axis("off")
    save(fig,"fresh-01-pong-inputs.png")
    r=np.array([0,0,1,0,-1,0,1],dtype=float);v=rally_returns(r,.9)
    whole=[];running=0.
    for x in r[::-1]:running=x+.9*running;whole.append(running)
    whole=np.array(whole[::-1])
    fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    x=np.arange(len(r))
    ax[0].stem(x,r);ax[0].set(xlabel="Decision",ylabel="Immediate reward",title="Three point events")
    ax[1].plot(x,v,"o-",label="Restart the return at each point")
    ax[1].plot(x,whole,"s--",label="Continue through the full game")
    ax[1].legend(fontsize=8);ax[1].set(xlabel="Decision",ylabel="Return",title="gamma = 0.9")
    for a in ax:a.grid(alpha=.18)
    save(fig,"fresh-02-rally-returns.png")
    rows=pg["history"];x=np.array([a["steps"] for a in rows]);y=np.array([a["raw_return"] for a in rows])
    fig,ax=plt.subplots(2,1,figsize=(10,7),layout="constrained")
    ax[0].plot(x,y,color="#bcc8cc",label="One complete game")
    ax[0].plot(x[29:],np.convolve(y,np.ones(30)/30,"valid"),color=COLORS[0],label="Last 30 complete games")
    ax[0].set(xlabel="Agent decisions",ylabel="Pong score",title="REINFORCE: 60 games, full-frame grayscale input");ax[0].legend(fontsize=9)
    ax[1].bar(np.arange(1,31),pg["test"]["scores"],color=COLORS[0])
    ax[1].axhline(pg["test"]["mean"],color=COLORS[2],linestyle="--",label=f'Mean {pg["test"]["mean"]:.3f}')
    ax[1].set(xlabel="Evaluation game",ylabel="Pong score",title="30 saved-checkpoint games, sampling from the policy");ax[1].legend()
    for a in ax:a.grid(axis="y",alpha=.18)
    save(fig,"fresh-03-pg-training.png")
    fig,ax=plt.subplots(figsize=(10.5,4.8),layout="constrained")
    for result,color in zip(dq,COLORS):
        rows=result["history"];x=np.array([a["steps"] for a in rows]);y=np.array([a["raw_return"] for a in rows])
        ax.plot(x[29:],np.convolve(y,np.ones(30)/30,"valid"),color=color,label=f'learning rate {result["config"]["lr"]:g}')
    ax.set(xlabel="Agent decisions",ylabel="Raw reward: last 30 life segments",title="Four newly initialized DQNs: 16,000 decisions each")
    ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.18)
    save(fig,"fresh-04-four-learning-rates.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for result,color in zip(dq,COLORS):
        rows=result["updates"];x=[a["steps"] for a in rows];label=f'lr {result["config"]["lr"]:g}'
        ax[0].plot(x,[a["q_mean"] for a in rows],color=color,label=label)
        ax[1].plot(x,[a["td_abs_mean"] for a in rows],color=color,label=label)
    ax[0].set(xlabel="Agent decisions",ylabel="Mean sampled Q",title="Value estimates on replay minibatches")
    ax[1].set(xlabel="Agent decisions",ylabel="Mean absolute TD error",title="Recorded every 25 optimizer updates",yscale="log")
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.18)
    save(fig,"fresh-05-q-and-td.png")
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    means=[a["test"]["mean"] for a in dq];labels=["3e-5","3e-4","3e-3","3e-2"]
    ax[0].bar(labels,means,color=COLORS)
    for i,value in enumerate(means):ax[0].text(i,value+.02,f"{value:.2f}",ha="center")
    ax[0].axhline(get("random-baselines.json")["dqn"]["mean"],color="#555",linestyle="--",label="Uniform random: 0.44")
    ax[0].set(xlabel="Learning rate",ylabel="Mean raw reward per life segment",ylim=(0,max(means)+.22),title="100 evaluation segments per frozen model");ax[0].legend(fontsize=8)
    zeros=[sum(v==0 for v in a["test"]["scores"]) for a in dq]
    ax[1].bar(labels,zeros,color=COLORS)
    for i,value in enumerate(zeros):ax[1].text(i,value+1,str(value),ha="center")
    ax[1].set(xlabel="Learning rate",ylabel="Zero-score segments out of 100",ylim=(0,105),title="How much of the distribution stays at zero?")
    for a in ax:a.grid(axis="y",alpha=.18)
    save(fig,"fresh-06-frozen-evaluation.png")
    event=get("captured-observations.json")["reward_event"]
    fig,ax=plt.subplots(1,2,figsize=(7,5.7),layout="constrained")
    for a,name,title in zip(ax,["raw-reward-before.png","raw-reward-after.png"],["Before the action","After: raw reward 4, clipped reward 1"]):
        a.imshow(Image.open(ROOT/"data"/name),interpolation="nearest");a.axis("off");a.set_title(title,fontsize=10)
    fig.suptitle("A recorded Breakout event, obtained with a hand-written pixel tracker",fontsize=10)
    save(fig,"fresh-07-observed-reward-clipping.png")
    bs=np.linspace(-2,4,201);prob=np.array([.25,.75]);scores=np.array([.75,-.25]);reward=np.array([3.,-1.])
    estimates=(reward[None,:]-bs[:,None])*scores[None,:]
    expectation=estimates@prob;variance=((estimates-expectation[:,None])**2)@prob
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    ax[0].plot(bs,expectation,color=COLORS[0]);ax[0].set(xlabel="Action-independent baseline b",ylabel="Expected scalar policy gradient",ylim=(0,1.1),title="Mean remains 0.75")
    ax[1].plot(bs,variance,color=COLORS[2]);ax[1].axvline(2,color="#555",linestyle="--");ax[1].set(xlabel="Baseline b",ylabel="Gradient variance",title="This example has zero variance at b = 2")
    for a in ax:a.grid(alpha=.18)
    save(fig,"fresh-08-baseline-variance.png")
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    atoms=np.array([-2,0,2]);old=np.array([.2,.5,.3]);new=np.array([0,.45,.55])
    ax[0].bar(atoms,old,width=.55,color=COLORS[0]);ax[0].set(title="Next-state distribution",ylabel="Probability",xlabel="Fixed atoms")
    ax[1].bar(atoms,new,width=.55,color=COLORS[1]);ax[1].set(title="Reward 1, gamma 0.5, then project",ylabel="Probability",xlabel="Same fixed atoms")
    for a in ax:a.set(xticks=atoms,ylim=(0,.65));a.grid(axis="y",alpha=.18)
    save(fig,"fresh-09-distribution-projection.png")
    return [p.name for p in FIG.glob("fresh-*.png")]

def notebook():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def py(s):cells.append(nbf.v4.new_code_cell(s))
    md("""# A3 Game Playing：從真實畫面走到一次參數更新
這份 Notebook 使用本輪從零訓練的 60 場 Pong 與四組 16,000 步 Breakout。先讀一個動作如何變成 reward，再看 policy gradient 和 DQN 分別更新了什麼。

完整實驗已經保存在 outputs；重跑本 Notebook 會讀取曲線、重算數學例子、做兩次實際梯度更新，最後執行原作業的 test.py。兩次更新使用記憶體中的模型副本。入口命令與結果都在本檔。""")
    py("""from pathlib import Path
import json,sys,subprocess
import numpy as np
import torch
from IPython.display import display,Image as DisplayImage
BASE=Path.cwd()
if not (BASE/'core.py').exists():
    BASE=BASE/'experiments/mlds2017-fall-a3-game'
sys.path.insert(0,str(BASE))
from core import Policy,QNet,td_target
from envs import pg_preprocess,rally_returns
from fresh_step import policy_step,q_step
torch.set_num_threads(1)
def load(name):
    return json.loads((BASE/'outputs'/name).read_text(encoding='utf-8'))
print('Package:',BASE.name)
print('PG parameters:',sum(p.numel() for p in Policy().parameters()))
print('DQN parameters:',sum(p.numel() for p in QNet().parameters()))""")
    md("""## 1. Pong 的輸入到底看見什麼？
原 starter 先把完整 RGB 畫面轉灰階，再縮成 80×80。這條新訓練路徑使用 OpenCV INTER_AREA；舊 helper 的 scipy.misc.imresize 是另一種縮圖實作。模型以相鄰畫面差分觀察移動，第一張依投影片第 6 頁使用目前畫面。""")
    py("""sample=np.load(BASE/'data/pong-episode.npz')
print('Recorded full game:',len(sample['actions']),'decisions; score',sample['rewards'].sum())
print('State shape:',sample['states'].shape,'dtype:',sample['states'].dtype)
display(DisplayImage(filename=str(BASE/'figures/fresh-01-pong-inputs.png')))""")
    md("""## 2. 一分結束，return 從哪裡重新累加？
從最後一個時間點往前計算。遇到非零 reward，先將 running 設成 0，再加上這一分；前一個 rally 的動作就會接到自己的輸贏。下面七步中，兩個正分與一個負分各自往前傳。""")
    py("""rewards=np.array([0,0,1,0,-1,0,1],dtype=float)
returns=rally_returns(rewards,.9)
print(np.column_stack([np.arange(len(rewards)),rewards,returns]))
print('Normalized:',(returns-returns.mean())/returns.std())
display(DisplayImage(filename=str(BASE/'figures/fresh-02-rally-returns.png')))""")
    md("""## 3. 正回饋如何增加剛選到的動作？
兩個動作的 logits 都從 0 開始。動作 0 被選中，權重為 +1 時，負 log likelihood 的梯度讓它更常被選；權重為 −1 時，方向反過來。""")
    py("""for weight in (1.,-1.):
    logits=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    loss=-weight*logits.log_softmax(0)[0]
    loss.backward()
    after=(logits.detach()-.1*logits.grad).softmax(0)
    print({'weight':weight,'loss_gradient':logits.grad.tolist(),'new_probabilities':after.tolist()})""")
    md("""## 4. baseline 改變波動，期待方向維持一致
設好動作機率 0.25、reward=3；另一動作機率 0.75、reward=−1。對好動作 logit，兩種 score-function 梯度分別是 0.75 與 −0.25。baseline b=2 讓兩種抽樣結果的梯度都等於 0.75。這個例子也提醒我們，最小變異 baseline 會受到梯度大小影響。""")
    py("""prob=np.array([.25,.75]); reward=np.array([3.,-1.]); score=np.array([.75,-.25])
for b in (0.,1.,2.):
    g=(reward-b)*score
    mean=float(prob@g)
    var=float(prob@((g-mean)**2))
    print({'baseline':b,'sample_gradients':g.tolist(),'expectation':mean,'variance':var})
display(DisplayImage(filename=str(BASE/'figures/fresh-08-baseline-variance.png')))""")
    md("""## 5. 用儲存模型剛採到的一整場軌跡，實際更新一次
pong-on-policy.npz 是 pg-reinforce.pt 自己抽樣得到的軌跡。程式重新算每個 action 的 log probability，對照採樣當時保存的值，再套用 rally return、標準化、時間方向加總、gradient clipping 和 RMSprop。這次 RMSprop 從新的 optimizer state 開始。""")
    py("""pg_step=policy_step()
print(json.dumps(pg_step,ensure_ascii=False,indent=2))""")
    md("""## 6. 60 場訓練實際發生了什麼？
Pong 以整場遊戲的淨得分計算。曲線從第 30 場才開始顯示 30 場移動平均；測試固定 30 場，policy 以 categorical sampling 選動作。看完圖，先回答：模型是否已經比隨機動作穩定地多接到球？""")
    py("""pg=load('pg-reinforce.json')
random_control=load('random-baselines.json')
print({'training_games':len(pg['history']),'decisions':pg['history'][-1]['steps'],
       'test_mean':pg['test']['mean'],'random_mean':random_control['pg']['mean'],
       'public_pdf_threshold':1})
display(DisplayImage(filename=str(BASE/'figures/fresh-03-pg-training.png')))""")
    md("""## 7. DQN 存的是 transition
160 筆真實 Breakout transition 以 uint8 保存四幀影像。reward 是 clipping 後的訓練值；raw_rewards 另外保留原始分數。模型讀到 batch 時才除以 255。""")
    py("""batch_data=np.load(BASE/'data/breakout-transitions.npz')
print({k:{'shape':list(batch_data[k].shape),'dtype':str(batch_data[k].dtype)} for k in batch_data.files})
print('Terminal transitions:',int(batch_data['terminals'].sum()))
print('Raw rewards:',np.unique(batch_data['raw_rewards'],return_counts=True))""")
    md("""## 8. DQN 與 Double DQN 用同一組資料算 target
DQN 在 target network 中找最大值。Double DQN 先用 online network 選 action，再去 target network 取該 action 的值。terminal 那列只留下當下 reward。""")
    py("""r=torch.tensor([1.,-1.,0.])
terminal=torch.tensor([0.,1.,0.])
target_next=torch.tensor([[2.,4.],[7.,5.],[1.,3.]])
online_next=torch.tensor([[5.,3.],[4.,8.],[9.,2.]])
print('DQN:',td_target(r,terminal,target_next,.9).tolist())
print('Double DQN:',td_target(r,terminal,target_next,.9,online_next).tolist())""")
    md("""## 9. 從 replay 抽 32 筆，真的更新一次
這次從四組學習率中的 3e−4 權重開始，target network 先複製同一份參數。targets 在 no_grad 內形成，梯度只進 online network。列印的最後一層變化量是這次 optimizer.step() 的實際結果。""")
    py("""dqn_step=q_step()
print(json.dumps(dqn_step,ensure_ascii=False,indent=2))""")
    md("""## 10. 真實獎勵 4，為什麼訓練只收到 1？
這兩張圖來自手寫像素追球控制器取得的一次 Breakout 事件。它的用途是抓到非 1 分的 reward，便於看清 clipping 的輸入與輸出。DQN 的四幀動作先累加 raw rewards，再取總和的正負號。""")
    py("""print(json.dumps(load('captured-observations.json')['reward_event'],ensure_ascii=False,indent=2))
print('Example: sign(sum([0,1,0,3])) =',np.sign(np.sum([0,1,0,3])))
display(DisplayImage(filename=str(BASE/'figures/fresh-07-observed-reward-clipping.png')))""")
    md("""## 11. 同一個超參數，四條完整曲線
四組 DQN 都訓練 16,000 個 agent decisions、使用相同初始 seed 與網路；只改 Adam learning rate。其他設定：warmup=512、每 4 步更新一次、每 500 步複製 target、gamma=0.99、batch=32、replay=4096、探索率在 10,000 步由 1 降至 0.1。""")
    py("""names=['dqn-lr-3e-5','dqn-lr-3e-4','dqn-lr-3e-3','dqn-lr-3e-2']
runs=[load(x+'.json') for x in names]
for run in runs:
    print({'learning_rate':run['config']['lr'],'decisions':run['config']['steps'],
           'updates':run['update_count'],'training_segments':len(run['history']),
           'test_mean':run['test']['mean']})
display(DisplayImage(filename=str(BASE/'figures/fresh-04-four-learning-rates.png')))""")
    md("""## 12. reward 曲線旁邊，一起看 Q 值與 TD error
Q 值是對未來 clipped return 的估計。若更新幅度很大，可以先對照 Q 與 target 的變化，再查看實際回報。下圖每 25 次 optimizer update 保存一次 minibatch 統計；不同設定探索到的畫面逐漸不同。""")
    py("""for run in runs:
    q=np.array([r['q_mean'] for r in run['updates']])
    td=np.array([r['td_abs_mean'] for r in run['updates']])
    print(run['config']['lr'],'Q range',q.min(),q.max(),'last sampled TD error',td[-1])
display(DisplayImage(filename=str(BASE/'figures/fresh-05-q-and-td.png')))""")
    md("""## 13. 凍結模型，讀完整 100 段分數
測試時關閉 reward clipping，epsilon 固定 0.01。每組 100 段包含 80 次非遊戲結束的失命，以及 20 次整場遊戲結束。分數分布的大量 0 與訓練曲線一樣值得看。四組共用一個訓練 seed；這一輪的排序描述的是這批實際紀錄。""")
    py("""for run in runs:
    test=run['test']
    print({'lr':run['config']['lr'],'mean':test['mean'],'std':test['std'],
           'life_losses':test['life_loss_count'],'game_overs':test['real_game_over_count'],
           'zero_scores':sum(x==0 for x in test['scores'])})
display(DisplayImage(filename=str(BASE/'figures/fresh-06-frozen-evaluation.png')))""")
    md("""## 14. 讓 2017 的原 test.py 呼叫四個方法
隨包 test.py 與 main.py 保留原始內容。environment.py 對接目前的 Gymnasium；agent_dir 裡兩個 agent 負責載入本輪權重、清空 PG 前一幀與回傳整數 action。這次命令會重新跑完 Pong 30 場、Breakout 100 段。""")
    py("""result=subprocess.run([sys.executable,str(BASE/'test.py'),'--test_pg','--test_dqn'],
                      cwd=BASE,capture_output=True,text=True,encoding='utf-8',check=True)
print(result.stdout)
(BASE/'outputs/fresh-notebook-cli.txt').write_text(result.stdout,encoding='utf-8')""")
    md("""## 15. Distributional DQN 多留下什麼？
例子固定 support 為 −2、0、2，下一狀態的質量為 0.2、0.5、0.3。reward=1、gamma=0.5 先把三個位置移到 0、1、2；中間位置 1 再分給相鄰的 0 與 2。最後質量為 0、0.45、0.55，期望值 1.1。""")
    py("""atoms=np.array([-2.,0.,2.]); probabilities=np.array([.2,.5,.3])
shifted=1+.5*atoms
projected=np.zeros(3)
for z,p in zip(shifted,probabilities):
    b=(np.clip(z,atoms[0],atoms[-1])-atoms[0])/2
    lo=int(np.floor(b));hi=int(np.ceil(b))
    if lo==hi:projected[lo]+=p
    else:
        projected[lo]+=p*(hi-b);projected[hi]+=p*(b-lo)
print({'shifted_atoms':shifted.tolist(),'projected_probability':projected.tolist(),
       'probability_sum':float(projected.sum()),'expected_return':float(projected@atoms)})
display(DisplayImage(filename=str(BASE/'figures/fresh-09-distribution-projection.png')))""")
    md("""## 16. 接著讀同目錄的另一組完整比較
pg.py／dqn.py／study.py 保留 128 場 Pong、20,000 步 DQN／Double DQN 與四組 epsilon decay。provenance.json 記錄重用的既有 2018 follow-along 權重；其中原 Atari wrapper 文字與 2017 相同。這組 PG 採裁切輸入、兩個 action，舊權重的首幀為零；DQN 採較寬 CNN、MSE 與 epsilon=0.025。讀比較結果時，先看這張設定表，再比較各自組內的變化。""")
    py("""provenance=json.loads((BASE/'provenance.json').read_text(encoding='utf-8'))
print(json.dumps(provenance['models'],ensure_ascii=False,indent=2))
study_path=BASE/'outputs/study.json'
if study_path.exists():
    study=json.loads(study_path.read_text(encoding='utf-8'))
    for route in study['routes']:
        print({'epsilon_decay':route['epsilon_decay_steps'],'steps':route['decisions'],
               'test_mean':route['evaluation']['mean_reward'],'origin':route['origin']})
else:
    print('The four-epsilon comparison is run with: python study.py')""")
    md("""## 17. 自己改一個設定，再把圖和理由寫在一起
重新訓練本輪路徑，使用 python train.py pg --label pg-new --episodes 60 --lr 0.0001，或 python train.py dqn --label dqn-new --steps 16000 --lr 0.0003。用新的 label 留下這次結果。延長步數時，也明確設定探索率衰減與 replay 容量，讓圖中的差異對得上你的實驗問題。

原作業 report 最多六頁：PG／DQN 架構、兩張學習曲線、同一 DQN 超參數的四組設定與解釋。新圖的橫軸使用 agent decisions；縱軸先選好完整遊戲或 life segment，再畫原始獎勵的最近 30 段平均。""")
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}})
    nbf.write(nb,ROOT/"fresh-training.ipynb")
    return {"cells":len(cells),"code_cells":sum(c.cell_type=="code" for c in cells)}

if __name__=="__main__":
    print(json.dumps({"figures":figures(),"notebook":notebook()},ensure_ascii=False))
