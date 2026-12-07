"""Build and execute the Deep RL (2) illustrated notebook."""
from pathlib import Path
import ast
import json
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

HERE=Path(__file__).resolve().parent
candidate_root=HERE.parents[2]
ROOT=candidate_root if (candidate_root/"assets/labs/deeprl2-2017-fall").resolve()==HERE else HERE
source=(HERE/"deeprl2_lab.py").read_text(encoding="utf-8")
nodes={n.name:ast.get_source_segment(source,n)
       for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
cells=[]
def md(text):cells.append(nbformat.v4.new_markdown_cell(text.strip()))
def code(text):cells.append(nbformat.v4.new_code_cell(text.strip()))
def figure(name):code(f'display(Image(filename=str(HERE / "{name}"), width=1000))')
def example(name,function,prints):code(nodes[function]+f'\n\nr["{name}"] = {function}()\nx = r["{name}"]\n'+prints)

md(r"""
# Deep RL (2)：把一次更新真的算完

2017 Fall ADL × MLDS，2017/12/04、12/07，陳縕儂老師的 Deep RL (2)。

這份 Notebook 從三筆獎勵開始，一路走到四個神經網路共同訓練的 DDPG。每個小例子都把輸入、目標、梯度和更新後的值列出來。讀到哪裡覺得抽象，就改那一格的數字，看看哪一條箭頭跟著動。

前十節使用編寫的固定算例；第十一節讀取已實際執行的三個 DDPG 訓練。將 <code>RUN_TRAINING</code> 設為 <code>True</code>，會用附檔重新收集互動、訓練和儲存結果。

原始課程：

- [59 頁官稿](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171204+171207_DeepRL2.pdf)
- [12/04 完整錄影](https://www.youtube.com/watch?v=Pu4PF9BhiRI)
- [12/07 完整錄影](https://www.youtube.com/watch?v=ftkOaymWxDs)

計算採 NumPy float64；真正的 DDPG 訓練採 PyTorch CPU float64。圖和保存的中間量都由附檔程式產生。
""")
code(r"""
from pathlib import Path
import json, math, sys
import numpy as np
from IPython.display import display, Image
np.set_printoptions(precision=8, suppress=True)
roots = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
relative = Path("assets/labs/deeprl2-2017-fall")
HERE = next((p / relative for p in roots if (p / relative / "results.json").exists()), Path.cwd())
assert (HERE / "results.json").exists()
sys.path.insert(0, str(HERE))
r = {}
print("NumPy", np.__version__)
print("本次使用資料夾：", HERE)
""")
code("\n\n".join(nodes[n] for n in ["softmax","finite_difference","error_max","to_json"]))

md(r"""
## 1. 同樣收到 1、2、3，MC 和 TD 會怎麼更新？

三個狀態目前估成 $(2,3,4)$，折扣 $\gamma=0.9$。最後一次獎勵 3 之後就到終點。

MC 把後面的實際獎勵全部加回來；TD(0) 先拿下一個狀態的現有估值接上。以下所有 target 都用更新前的 $(2,3,4)$，每個不同的狀態更新一次。

$$
\begin{aligned}
G_t&=r_t+\gamma G_{t+1},\\
y_t^{TD}&=r_t+\gamma V(s_{t+1}),\\
V_{\mathrm{new}}(s_t)&=V(s_t)+\alpha[y_t-V(s_t)].
\end{aligned}
$$

這裡的 $r_t$ 是「在 $s_t$ 做完動作後拿到的獎勵」，對應 Sutton 書的 $R_{t+1}$。終點後的 bootstrap 為 0。
""")
example("mc_td","mc_td_example",r"""
print("MC returns:", x["mc_returns"])
print("TD targets:", x["td_targets"])
print("MC updated:", x["mc_updated"])
print("TD updated:", x["td_updated"])
""")
figure("01-mc-td.png")
md(r"""
第一個 MC target 是 $1+0.9(2)+0.9^2(3)=5.23$；TD target 是 $1+0.9(3)=3.7$。第二個狀態的 TD target 反而比較大，因為它接上的估值 4 高於後來實際收到的 3。

把 <code>values[1]</code> 改大，再跑這節：第一個 TD target 會移動，MC return 仍由已發生的獎勵決定。
""")

md(r"""
## 2. DQN 的 target 在這一次更新裡先固定住

當前 $Q=2$，獎勵為 1，target network 對下一個狀態給 $(3,1)$：

$$
\begin{aligned}
y&=1+0.9(3)=3.7,\\
L&=\tfrac12(Q-y)^2=1.445,\\
\frac{\partial L}{\partial Q}&=Q-y=-1.7.
\end{aligned}
$$

學習率 0.1 會把 $Q$ 推到 2.17。程式用固定的 <code>y</code> 計算 finite difference，所以測到的是這一步真正採用的梯度。

同一格也列出兩個容易接錯的計算圖：讓 target 的參數參與微分，以及把同一個純量參數放到等號兩側。你可以直接看到多出哪一段導數。

來源：[DQN 2013](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf) 的 bootstrap 回歸，以及 [DQN 2015](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf) 的 target network。
""")
example("dqn","dqn_example",r"""
for k in ["target","half_squared_loss","online_gradient","updated_q",
          "target_network_gradient","unstopped_two_network_gradients",
          "tied_parameter_full_gradient","tied_parameter_updated_q"]:
    print(k, x[k])
""")
md(r"""
把 target 的兩個參數也接上微分時，對它們的梯度會是 $(1.53,0)$。若「當前 Q」與「下一步 Q」都使用同一個 $\theta$，完整微分又會產生 $1-\gamma=0.1$，更新只有 2.017。DQN 這一步的更新用的是固定 target 所得到的 2.17。

實際 PyTorch loop 會在計算 target 的區塊用 <code>torch.no_grad()</code>；計算目前 $Q(s,a)$ 的區塊保留計算圖。
""")

md(r"""
## 3. Double DQN：選動作和評分各交給誰？

online 對下一個狀態給 $(2,5)$，選第 2 個動作；target 對兩個動作給 $(4,3)$，所以第 2 個動作的評分是 3。

$$
\begin{aligned}
a_*&=\arg\max_a Q_{\mathrm{online}}(s',a),\\
y_{\mathrm{Double}}&=r+\gamma Q_{\mathrm{target}}(s',a_*).
\end{aligned}
$$

同一組數字得到 Double target 3.7；直接取 target 最大值的 DQN target 是 4.6。

接著把兩個真實 Q 都設為 0，讓兩套估計各有獨立、等機率的 $\pm1$ 誤差。程式列舉完整 16 種組合，平手固定選第一個。

來源：[Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)。
""")
example("double","double_example",r"""
print("online 選到第幾個動作：", x["selected_action_zero_based"] + 1)
print("Double / DQN targets:", x["double_target"], x["dqn_target"])
b = x["exact_bias_demo"]
print("完整組合數：", len(b["joint_cases"]))
print("同一估計取最大值的期望：", b["expected_max"])
print("用獨立估計評分的期望：", b["expected_independent_evaluation"])
""")
figure("02-dqn-double.png")
md(r"""
這裡的正偏差 0.5 來自「選最大值」這個運算。兩套估計獨立時，選中哪個動作都不會改變另一套估計的零均值；右圖因此得到 0。神經網路的兩套估計可能相關，實際結果可以再沿著這個條件分析。
""")

md(r"""
## 4. PER：多抽到的樣本，每次要乘多少？

四筆 TD error 是 $(-0.5,1.5,-3.5,0.5)$，加上 $\epsilon=0.5$ 得到 priority $(1,2,4,1)$。先用 $\alpha=\beta=1$，讓分數保持好算：

$$
\begin{aligned}
p_i&=|\delta_i|+\epsilon,\\
P(i)&=\frac{p_i^\alpha}{\sum_jp_j^\alpha},\\
w_i&=[N P(i)]^{-\beta}.
\end{aligned}
$$

這裡把每筆樣本的更新方向縮成一個純量 $\delta_i$，比較抽樣前後的期望。原始 IS 權重為 $(2,1,0.5,2)$；除以整個 buffer 的最大權重 2 後，得到 $(1,0.5,0.25,1)$。

來源：[Prioritized Experience Replay](https://arxiv.org/pdf/1511.05952)。
""")
example("per","per_example",r"""
print("priorities:", x["priorities"])
for key, value in x["main"].items():
    print(key, value)
print("均勻抽樣的平均 delta:", x["uniform_mean_delta"])
print("alpha=.6, beta=.4:", x["fractional"])
""")
figure("03-per.png")
md(r"""
未加權的抽樣平均是 −1.375；乘原始 IS 權重後是 −0.5，和均勻抽樣一致。再除以共同的 2，期望更新縮為 −0.25，方向保留、步長減半。

<code>fractional</code> 另外列出 $\alpha=0.6,\beta=0.4$。改小 $\alpha$，抽樣分布會更接近均勻；$\beta$ 控制修正抽樣偏差的程度。
""")

md(r"""
## 5. Dueling：改一個動作，為什麼三個 Q 都動了？

設 $V=3$、raw advantage 為 $(1,2,6)$。減去平均 3，再加上 $V$：

$$
Q_i=V+A_i-\bar A.
$$

這樣 $V$ 就等於所有 $Q_i$ 的平均。raw advantage 仍可整組加上同一個常數，組合出的 Q 不變。

現在只訓練第 2 個動作，target 4，使用 half-squared loss 和學習率 0.1。計算圖中的平均項，把梯度送回每一個 raw advantage：

$$
\frac{\partial Q_i}{\partial A_j}
=\mathbf1[i=j]-\frac13.
$$

來源：[Dueling Network Architectures](https://arxiv.org/abs/1511.06581)，mean-centering 的組合式。
""")
example("dueling","dueling_example",r"""
for k in ["centered_advantages","q","dq_draw_A","gradient_V","gradient_raw_A",
          "delta_V","delta_raw_A","updated_V","updated_raw_A","updated_q"]:
    print(k, x[k])
print("raw A 全加 10 後的 Q:", x["q_after_common_offset"])
print("解析梯度與 finite difference 最大差：", x["finite_difference_error"])
""")
figure("04-dueling.png")
md(r"""
$V$ 增加 0.2；raw A 的更新是 $(-0.0666667,0.1333333,-0.0666667)$。組合後的新 Q 約為 $(1.1333333,2.3333333,6.1333333)$。

第二個 Q 朝 target 4 移動；另外兩個也收到共享的 V 更新與平均項帶來的改變。把 mean-centering 換成 max-centering，可以再看 <code>max_centered_q</code>，這時 V 會對應最大的 Q。
""")

md(r"""
## 6. Baseline 降低起伏，entropy 改變目標

兩個動作的機率為 $(0.25,0.75)$，各自固定拿到回報 $(1,3)$，所以平均回報是 2.5。對 softmax logits 的 score 向量是：

$$
\nabla_z\log\pi(a)=e_a-\pi.
$$

把每個動作的「回報減 baseline」乘進去，就得到這次抽到它時的梯度。下方直接把兩種可能用機率加權，計算平均與變異數。

baseline 取 $V=2.5$ 時，單一座標的梯度變異數從 0.421875 降到 0.1875。這個小例子還能算出最小化梯度變異數的 baseline：

$$
b_*=\frac{\mathbb E[R\|\nabla\log\pi\|^2]}
{\mathbb E[\|\nabla\log\pi\|^2]}=1.5.
$$

回報梯度加上 entropy regularizer 的梯度後，優化的是 $J+\eta H(\pi)$。這裡取 $\eta=0.1$。

來源：[A3C](https://arxiv.org/pdf/1602.01783) 的 advantage 與 entropy 更新；最小變異 baseline 的數值在這裡由兩個動作直接列舉。
""")
example("policy_gradient","policy_gradient_example",r"""
for key in ["no_baseline","value_baseline","variance_minimizing_baseline"]:
    print("\n", key)
    print("sample gradients:", x[key]["sample_gradients"])
    print("expected gradient:", x[key]["expected_gradient"])
    print("coordinate variance:", x[key]["coordinate_variance"])
print("\nH(pi):", x["entropy"])
print("entropy gradient:", x["entropy_gradient"])
print("combined gradient:", x["entropy_regularized_expected_gradient"])
""")
figure("05-policy-gradient.png")
md(r"""
### policy 和 value 共用參數時，actor 的 advantage 先當成權重

設同一個純量 $\theta$ 同時控制 logits $(\theta,0)$ 和 $V=\theta$，抽到動作 1，回報 $G=2$，目前 $\theta=0.4$。

actor loss 用 $-\log\pi(a)\,\mathrm{stopgrad}(G-V)$；value loss 另外用 $\frac12(V-G)^2$。這樣 actor 更新沿著選動作的機率走，value 更新沿著預測誤差走，兩條路再共同改變共享參數。
""")
code(r"""
z=r["policy_gradient"]["shared_trunk_detach"]
for k,v in z.items():
    print(k,v)
""")
md(r"""
正確的 actor-loss 梯度約為 −0.642100；如果讓 advantage 裡的 V 也接進同一次 actor 微分，會多出 $\log\pi(a)$，變成 −1.155115。value loss 自己的梯度是 −1.6，應從 value loss 的那條計算路徑加入。
""")

md(r"""
## 7. A3C：先從 rollout 尾端回推，再把梯度送回去

獎勵為 $(1,-0.5,2)$、$\gamma=0.9$。rollout 在尚未結束的狀態 $s_3$ 暫停，critic 給 $V(s_3)=4$：

$$
\begin{aligned}
R_3&=4,\\
R_2&=2+0.9R_3=5.6,\\
R_1&=-0.5+0.9R_2=4.54,\\
R_0&=1+0.9R_1=5.086.
\end{aligned}
$$

若 $s_3$ 是真正終點，尾端改成 0，再把同一條獎勵序列往回算。

這節採 A3C 原論文的 rollout 更新慣例：每個位置使用局部折扣回報，沒有另外乘從 episode 開頭累積的 $\gamma^t$。實作起始分布下的折扣目標時，依該目標的梯度推導加入對應的時間權重。

來源：[Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/pdf/1602.01783)。
""")
example("a3c","a3c_example",r"""
print("nonterminal n-step returns:",x["n_step_returns"])
print("advantages:",x["advantages"])
print("true-terminal returns:",x["terminal_returns"])
print("value-loss gradients:",x["value_loss_gradients"])
print("arrival-order example:",x["asynchronous_scalar_demo"])
""")
figure("06-a3c.png")
md(r"""
右圖把兩個 worker 的梯度抵達過程縮成 $\max_\theta-\frac12(\theta-2)^2$。兩個 worker 都從 $\theta=0$ 複製參數，算出梯度 2。A 先送到，參數變 0.2；B 的舊梯度接著送到，變 0.4。若 B 在 0.2 重新算，梯度會是 1.8，結果是 0.38。

這段順序運算讓「stale gradient」有具體的差距。真正 A3C 的 worker 會各自收集 rollout，梯度的抵達順序由執行時間決定。
""")

md(r"""
## 8. DPG：critic 對動作的斜率，怎麼傳回 actor？

使用線性 actor 與固定 critic：

$$
\begin{aligned}
\mu_\theta(s)&=\theta_0s+\theta_1,\\
Q(s,a)&=-(a-0.5s)^2+0.2s.
\end{aligned}
$$

初始 $\theta=(0.2,0.1)$，固定三個狀態 $(-1,0.5,2)$。對每個狀態先求 $\partial Q/\partial a$，再乘上 actor 的導數 $(s,1)$：

$$
\begin{aligned}
g(s)&=\nabla_\theta\mu_\theta(s)\,
       \left.\frac{\partial Q(s,a)}{\partial a}\right|_{a=\mu_\theta(s)},\\
g&=\frac13\sum_sg(s).
\end{aligned}
$$

這個 mean-Q 目標使用固定的三狀態分布。原論文的 on-policy theorem 使用策略的折扣訪問分布；off-policy Eq.15 對固定行為分布取平均並採近似梯度。

來源：[DPG 主文 p4–5](https://proceedings.mlr.press/v32/silver14.pdf)、[完整證明](https://proceedings.mlr.press/v32/silver14-supp.pdf)。
""")
example("dpg","dpg_example",r"""
for k in ["actions","q_values","dQ_da","actor_jacobian_rows",
          "per_state_actor_gradients","mean_actor_gradient","updated_theta",
          "updated_actions","mean_Q","updated_mean_Q"]:
    print(k,x[k])
print("gradient finite difference:",x["finite_difference_gradient"])
print("maximum error:",x["finite_difference_error"])
""")
figure("07-dpg.png")
md(r"""
三個狀態分別貢獻 $(0.8,-0.8)$、$(0.05,0.1)$、$(2,1)$，平均為 $(0.95,0.1)$。學習率 0.1 的一步更新把參數移到 $(0.295,0.11)$。

critic 權重在這一步固定；它對 action 的斜率仍然參與反傳。後面的實際 DDPG loop 會直接照這條路徑做。
""")

md(r"""
## 9. 四個網路，把 DDPG 的一次更新拆開

兩筆 replay 資料的狀態為 $(1,-0.5)$，當時做過的動作為 $(0.2,-0.4)$，獎勵為 $(0.5,-0.2)$，下一狀態為 $(0.8,-0.2)$；第二筆已到真正終點。

actor 使用 $\mu_\theta(s)=\theta_0s+\theta_1$，critic 使用 $Q_w(s,a)=w_ss+w_aa+b$。各網路初值都列在程式裡。

1. target actor 先產生下一動作，再交給 target critic 估值。
2. critic 用 replay 裡真正做過的動作，追固定 TD target。
3. actor 用目前策略產生的動作，沿更新後 critic 的 $\partial Q/\partial a$ 移動。
4. 兩個 target 各自向新的 online 參數移動。

$$
\begin{aligned}
y_i&=r_i+\gamma(1-d_i)\bar Q(s_i',\bar\mu(s_i')),\\
\bar\theta&\leftarrow\tau\theta+(1-\tau)\bar\theta.
\end{aligned}
$$

這裡選 $\tau=0.1$、兩個學習率都 0.1，方便看見一步變化。原論文使用的 $\tau=0.001$ 與其他超參數列在 [DDPG p11](https://arxiv.org/abs/1509.02971)；演算法順序在 p5。
""")
example("ddpg","ddpg_example",r"""
for k in ["actor_before","target_actor_before","critic_before","target_critic_before",
          "target_actions","target_q","stopped_targets","q_on_replay_actions",
          "critic_gradient","critic_after","actor_actions_before","dQ_da_after_critic_step",
          "actor_ascent_gradient","actor_after","target_actor_after","target_critic_after"]:
    print(k,x[k])
""")
figure("08-ddpg.png")
md(r"""
第二筆的 target critic 算到 0.002；因為已到終點，bootstrap 乘上 0，TD target 保持獎勵 −0.2。第一筆仍會往後走，得到 $0.5+0.9(0.342)=0.8078$。

OU 噪聲也能逐步算。取 $\theta_{OU}=0.15,\sigma=0.2,\Delta t=1$，固定常態輸入 $(0.5,-1,0.25,0)$：

$$
x_{t+1}=x_t+\theta_{OU}(\mu-x_t)\Delta t
+\sigma\sqrt{\Delta t}\epsilon_t.
$$

初值 0 依序得到 $0.1,-0.115,-0.04775,-0.0405875$。圖中另一條曲線把 online 參數固定為 1，讓 target 從 0 慢慢追上，用來看 soft update 的速度。
""")
code(r"""
print("OU:",r["ddpg"]["ou"])
print("critic/actor finite-difference errors:",r["ddpg"]["finite_difference_errors"])
""")

md(r"""
## 10. 模型每步只差一點，往前想十步會怎樣？

真實動態是 $x'=0.9x+0.5a$，模型使用 $x'=0.95x+0.5a$。從 1 出發，固定 $a=0$。

第一步差 0.05；之後模型繼續用自己的預測當輸入。沿這條真實軌跡，每步模型誤差不超過 0.05，模型對狀態的 Lipschitz 常數是 0.95：

$$
\begin{aligned}
e_{t+1}&\le0.95e_t+0.05,\\
e_t&\le0.05\sum_{k=0}^{t-1}0.95^k.
\end{aligned}
$$

這節直接使用明確指定的兩個教學模型，觀察 imagined rollout 如何累積誤差。
""")
example("model_error","model_error_example",r"""
for k in ["true_states","imagined_states","state_errors","accumulated_error_bound",
          "true_discounted_return","imagined_discounted_return","discounted_return_error"]:
    print(k,x[k])
""")
figure("09-model-error.png")
md(r"""
十步後的狀態差約 0.2500585，上界約 0.4012631。獎勵取 $-x^2$，使用前十筆獎勵與折扣 0.9，真實回報約 −3.533612，模型預測約 −4.660472。

模型預測狀態消退得比較慢，因此這個例子把後面的懲罰估得更重。做 planning 時，可以沿著這個方向檢查：模型偏差經過多步展開，會把哪種動作排在前面？
""")

md(r"""
### 看看解析梯度和直接擾動參數的結果

finite difference 每次把同一個目標函數中的一個參數往左右移 $10^{-6}$。target 或 advantage 固定的地方，左右兩次也使用同一份固定值，才能對應到本節的計算圖。
""")
code(r"""
checks={
    "Dueling":r["dueling"]["finite_difference_error"],
    "DPG":r["dpg"]["finite_difference_error"],
    "DDPG critic":r["ddpg"]["finite_difference_errors"]["critic"],
    "DDPG actor":r["ddpg"]["finite_difference_errors"]["actor"],
    "PG entropy":error_max(r["policy_gradient"]["entropy_gradient"],
                           r["policy_gradient"]["entropy_finite_difference"]),
    "PG expected reward":error_max(r["policy_gradient"]["expected_reward_gradient"],
                                   r["policy_gradient"]["reward_gradient_finite_difference"]),
}
for name,error in checks.items():
    print(f"{name:20s} {error:.3e}")
""")

md(r"""
## 11. 真正訓練一次 DDPG：把一維狀態拉回零

環境每一步做：

$$
\begin{aligned}
x_{t+1}&=0.85x_t+0.35a_t,\\
r_t&=-x_t^2-0.05a_t^2,\\
a_t&\in[-1,1].
\end{aligned}
$$

agent 只取得 $(x,a,r,x')$，actor 更新經過學到的 critic。actor 和 critic 各有兩層 32 個單元的 ReLU 隱藏層；critic 在第二層接入 action，actor 最後用 tanh 輸出動作。

| 設定 | 本實驗 |
|---|---:|
| seeds | 17、29、41 |
| 每個 seed 的互動數 | 6000 |
| 隨機動作 warmup | 前 512 步 |
| replay 容量 / batch size | 20000 / 64 |
| actor / critic Adam 學習率 | 0.001 / 0.002 |
| $\gamma$ / $\tau$ | 0.95 / 0.01 |
| 探索 OU | $\theta=0.15,\sigma=0.2,\Delta t=1$ |
| critic loss | $\frac12\operatorname{mean}(Q-y)^2$ |
| actor loss | $-\operatorname{mean}Q(x,\mu(x))$ |

**收集資料的 40 步是截斷。** 這個任務持續運作；到第 40 步時，先存下該動作造成的真正下一狀態，target 保留 bootstrap，再從新的初始狀態開始收集。環境裡沒有真正終點。

每次評估則關閉噪聲，用相同九個初始狀態加總前 40 步的折扣獎勵。下方的 eval return 都指這個有限長度的觀察窗口。

完整訓練程式是附檔 <code>ddpg_train.py</code>。以下預設讀取已完成的實驗；把開關改為 True，即可重新訓練三個 seed。
""")
code(r"""
RUN_TRAINING = False
if RUN_TRAINING:
    from ddpg_train import run_experiment
    training = run_experiment(steps=6000, seeds=(17,29,41))
    from make_figures import make_figures
    make_figures()
else:
    training = json.loads((HERE / "training-results.json").read_text(encoding="utf-8"))
print("環境與執行版本：", training["metadata"])
for run in training["runs"]:
    print("seed",run["seed"],
          "互動",run["environment_steps"],
          "更新",run["gradient_updates"],
          "最後 eval return",run["final_evaluation"]["mean_discounted_return"])
print("跨 seed 結果：",training["aggregate"])
""")
figure("10-ddpg-training.png")
md(r"""
三個 seed 的最後回報約為 −1.464、−1.432、−1.402；固定 $a=0$ 約為 −2.989，手寫回授 $a=\operatorname{clip}(-2x,-1,1)$ 約為 −1.332。

這裡的獎勵是負的成本，數值越接近零越好。固定不動作也會讓狀態慢慢衰減，但前幾步離零較遠，累積的成本較大。學到的策略會更快把狀態拉近零，最後仍留有小偏移；右上與左下兩張圖可以一起看這個現象。

曲線後段有回落。每個 seed 的最後 checkpoint 都保留下來，回報表使用第 6000 步；沿曲線追查中途 checkpoint，可以看到策略變化和評分變化的關係。
""")
code(r"""
for name, value in training["baselines"].items():
    print(name,
          "40步折扣回報",value["mean_discounted_return"],
          "最後 |x| 平均",value["mean_absolute_final_state"])
zero_cost = -training["baselines"]["zero_action"]["mean_discounted_return"]
final_cost = -training["aggregate"]["mean_final_return"]
print("相對固定不動作，平均折扣成本減少比例：", 1-final_cost/zero_cost)
for run in training["runs"]:
    best = max(run["eval_history"],key=lambda h:h["mean_discounted_return"])
    print("seed",run["seed"],
          "最佳已記錄 eval 步數",best["environment_step"],
          "最佳已記錄值",best["mean_discounted_return"],
          "末次值",run["final_evaluation"]["mean_discounted_return"])
""")

md(r"""
### 第一次更新：target 固定，動作梯度仍走得通

第一個 minibatch 在第 512 步抽出，保存了 64 筆資料，以及更新前後的四個網路。每個參數的梯度、Adam 一階與二階狀態也一起保存。

以下取出前五筆來看。critic 用 replay action；actor 重新產生 current action。actor 更新時 critic 參數固定，<code>dQ_da</code> 仍然有值。
""")
code(r"""
first=json.loads((HERE/"first-update-seed-17.json").read_text(encoding="utf-8"))
print("更新發生於環境步數：",first["environment_step"])
print("batch columns:",first["batch_columns"])
print("前五筆 batch:\n",np.array(first["batch"])[:5])
for key in ["target_actions","target_next_q","stopped_targets",
            "critic_prediction_before","actor_actions_before","dQ_da"]:
    print(key,np.array(first[key])[:5].ravel())
print("critic loss:",first["critic_loss"],"actor loss:",first["actor_loss"])
print("actor update期間critic各參數的gradient：",first["critic_gradients_during_actor"])
print("target actor gradient：",first["target_actor_gradients"])
""")

md(r"""
### 沿資料追：第 40 步到底存了什麼？

trace 的每一列對應一次環境互動。第 40 步的 <code>truncated</code> 是 1，<code>true_terminal</code> 是 0，<code>next_state</code> 仍是剛剛那個動作造成的狀態。第 41 步才從新的初始狀態出發。

每次更新的 minibatch 索引也有保存，可以從任何一次更新回到當時使用的資料。
""")
code(r"""
trace=np.load(HERE/"training-trace-seed-17.npz",allow_pickle=False)
columns=training["runs"][0]["trace_columns"]
print("trace欄位：",columns)
for row_index in [38,39,40]:
    print("互動",row_index+1,dict(zip(columns,trace["transitions"][row_index])))
print("互動矩陣：",trace["transitions"].shape)
print("minibatch索引矩陣：",trace["sampled_replay_indices"].shape)
print("第一次更新索引前10個：",trace["sampled_replay_indices"][0,:10])
print("第一次更新對應互動步數：",trace["update_environment_steps"][0])
""")

md(r"""
### 載入最後的 actor，重走同一組評估

下面從第 6000 步的 checkpoint 重建 actor，再對九個初始狀態跑相同的 40 步。這一格只需要前向運算，就能重現保存的回報與軌跡。
""")
code(r"""
import torch
from ddpg_train import Actor, actor_policy, evaluate
torch.set_num_threads(1)
for seed in training["metadata"]["seeds"]:
    saved=json.loads((HERE/f"checkpoint-seed-{seed}-step-6000.json").read_text(encoding="utf-8"))
    actor=Actor().double()
    actor.load_state_dict({k:torch.tensor(v,dtype=torch.float64)
                           for k,v in saved["networks"]["actor"].items()})
    reproduced=evaluate(actor_policy(actor))
    original=next(run for run in training["runs"] if run["seed"]==seed)["final_evaluation"]
    print("seed",seed,
          "重算回報",reproduced["mean_discounted_return"],
          "state最大差",error_max(reproduced["states"],original["states"]),
          "return最大差",error_max(reproduced["discounted_returns"],original["discounted_returns"]))
""")

md(r"""
## 接著改哪一個地方？

- 想看 bootstrap 的影響：改第一節的初始 value，或第七節的尾端 value，手算一次再執行。
- 想看抽樣和權重：改 PER 的 $\alpha,\beta$，追蹤期望更新與單次權重。
- 想看 actor 與 critic 的拉扯：在 <code>ddpg_train.py</code> 改 actor 學習率，保持 seeds 和評估初始狀態相同，重畫整條曲線。
- 想看慢 target 的代價：改 $\tau$，同時讀回報、critic loss 和最後的策略形狀。
- 想看模型預測怎麼影響回報：把第十節的模型係數改到 0.85，觀察 imagined return 的偏差方向。

固定算例由 <code>deeprl2_lab.py</code> 寫入 <code>results.json</code>；訓練由 <code>ddpg_train.py</code> 寫入 <code>training-results.json</code>。改完程式後，執行 <code>make_figures.py</code> 會把最新數值畫成十張圖。

原文對照：

- [DQN 2013](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf)
- [Double DQN](https://arxiv.org/abs/1509.06461)
- [Prioritized Experience Replay](https://arxiv.org/pdf/1511.05952)
- [Dueling](https://arxiv.org/abs/1511.06581)
- [A3C](https://arxiv.org/pdf/1602.01783)
- [DPG 主文](https://proceedings.mlr.press/v32/silver14.pdf)與[補充證明](https://proceedings.mlr.press/v32/silver14-supp.pdf)
- [DDPG，1509.02971v5](https://arxiv.org/abs/1509.02971)
""")

nb=nbformat.v4.new_notebook(cells=cells)
nb.metadata={
    "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
    "language_info":{"name":"python","version":sys.version.split()[0]},
    "lesson":{"title":"Deep RL (2), 2017 Fall","worked_example_groups":10,
              "training_seeds":[17,29,41],"training_steps_per_seed":6000}}
canonical=ROOT/"notebooks/20261121-deeprl2-2017-fall.ipynb"
canonical.parent.mkdir(parents=True,exist_ok=True)
nbformat.write(nb,canonical)
km=KernelManager(kernel_name="python3")
km.kernel_spec.argv[0]=sys.executable
client=NotebookClient(nb,km=km,timeout=180,allow_errors=False)
client.execute(cwd=str(HERE))
km.shutdown_kernel(now=True)
nbformat.write(nb,canonical)
nbformat.write(nb,HERE/"deeprl2_2017_fall.ipynb")
summary=dict(
    notebook=str(canonical.relative_to(ROOT)),
    cells=len(nb.cells),
    code_cells=sum(c.cell_type=="code" for c in nb.cells),
    markdown_cells=sum(c.cell_type=="markdown" for c in nb.cells),
    image_outputs=sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
    errors=[o for c in nb.cells for o in c.get("outputs",[]) if o.output_type=="error"])
print(json.dumps(summary,ensure_ascii=False,indent=2))
write_path=ROOT/"sources/notes/20261121-fall2017-deeprl2-full-notebook-execution.json"
write_path.parent.mkdir(parents=True,exist_ok=True)
write_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
