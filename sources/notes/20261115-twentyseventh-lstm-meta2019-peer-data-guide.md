# LSTM learned optimizer 2019：獨立數值讀取入口

- Base：20261115-twentyseventh-lstm-meta2019
- Lesson：lstm-learned-optimizer-2019
- 主程式：experiments/lstm_learned_optimizer2019.py
- 固定權重評估／機制：experiments/lstm_learned_optimizer2019_analysis.py
- 繪圖：experiments/lstm_learned_optimizer2019_figures.py
- OUT：experiments/output/lstm-learned-optimizer-2019/
- Canonical peer：sources/notes/20261115-twentyseventh-lstm-meta2019-peer-numerical.json/.md

主 18 模型已完成、輸出固定。不要重訓。Notebook seed73 正在原 process 執行，完成會另通知；可先核主實驗與固定權重機制。

## 模型與任務

18 組 = family {quadratic,fewshot} × kind {step,delta,gates} × seed {11,29,47}。CPU 單執行緒 float64。每組 outer 600 步、每步 4 個任務，10,800 次 outer Adam；quadratic 每任務 20 inner 步、fewshot 10 步，合計 648,000 次 task-inner updates。

quadratic：d=10；Q 由常態矩陣 QR；lambda 在 [.1,10] log-uniform；H=Q diag(lambda) Q^T；中心與初始 theta 為獨立標準常態。
loss = .5 (theta-center)^T H (theta-center)，不除 d；gradient=H(theta-center)。
outer objective = 20 個「更新後」loss 與 4 tasks 的平均。

fewshot：d=8；beta ~ N(mu,.25I)，mu=linspace(-.8,.8,8)。
每任務 support 6、query 64，X 標準常態，y=X beta + N(0,.01)。
support/query loss = .5 mean((prediction-y)^2)，gradient = X^T residual / 6。
outer objective = 第 10 步 query loss 的 4 tasks 平均。
三個 kind 都學 initial vector（8 參數），初始全零。

每 seed 2400 個獨立任務，data seed=seed*100+1；三種方法在同 seed 使用相同資料次序。
validation 64 tasks seed84001；test128 tasks seed84002，對所有模型固定。validation 的 final loss 只在 outer0,100,...,600 記錄；np.argmin 取最早最小值。test 不選模。

## 更新規則

step：eta=maxlr*sigmoid(logit_lr)，maxlr quadratic=.2、fewshot=1，起始 eta=.05。theta'=theta-eta*g。參數量1/9。

delta：兩層普通 LSTM，每層 hidden12，輸入 preprocess(g) 與 preprocess(loss) 共4維；第二層輸出經 linear 再乘 .1 成為 delta，theta'=theta+delta。參數量2029/2037。

gates：一層普通 LSTM hidden12；兩個 head 各吃 [h,theta,previous gate PREACTIVATION]，經 sigmoid 得 f/i；theta'=f*theta-i*g。前一 gate 狀態保留的是 logit，非 sigmoid 值。f bias=logit(.995)、i bias=logit(.05)。參數量846/854。

普通 LSTM W 順序 i,f,o,z；candidate=tanh(z)，c'=sigmoid(f)c+sigmoid(i)tanh(z)，h'=sigmoid(o)tanh(c')。forget bias=1。初始 h/c/gate logits 均零。每座標狀態獨立、更新器權重共享。

preprocess p=10：
abs(g)>=exp(-10): [log(abs(g))/10,sign(g)]；
其餘 [-1,exp(10)*g]。loss 同樣預處理，逐座標重複。

## 微分圖與 Adam

訓練時 support gradient 及 support loss 都 detach 後餵更新器（包含 gates 的 -i*g 路徑）；theta 的直接傳遞、gate 對 theta 的依賴、LSTM h/c 跨步鏈都保留。完整 20/10 步在一個 outer 圖內，沒有在其中另截 hidden state。這是梯度輸入近似，與完整 Hessian 路徑在 mechanisms 分別比較。

Adam lr=.003, betas=(.9,.999), eps=1e-8。raw global L2 gradient clip 到1；PyTorch clip_grad_norm_ 使用 1/(norm+1e-6) 並 clamp max1。Adam epsilon 在 bias-corrected sqrt(v) 外相加。每個 parameter 的 exp_avg/exp_avg_sq 保存按 named_parameters 次序串接。

## NPZ 保存格式

每組 stem family-kind-sSEED：
- JSON：parameter_layout（name/shape/count）、選模停點、參數量、設定與結果。
- NPZ：initial_weights；weights_before[600,P]；outer_raw_grads[600,P]；outer_losses[600]；outer_grad_norms[600]。
- checkpoint_weights[7,P]；checkpoint_steps[7]；validation_final_losses[7]。
- selected_index、selected_weights、final_weights、final_m、final_v。
- first_theta[T+1,4,d]、first_query_losses[T+1,4]、first_support_losses[T,4]、first_gradients[T,4,d]；kind 對應 first_eta/first_forget 或 first_delta；final_h1/c1。
- first_grad_clipped、first_weights_after、first_m、first_v。
- test_*、validation_*：完整選定模型軌跡，與 first 同定義。

每一步 outer 的任務在 data-family-sSEED.npz 的 [4*t:4*(t+1)]，足以重建所有 forward/backward/Adam；weights_before 可直接核前後更新，不需重訓。

## 固定權重評估

evaluation.json 共129 records，baseline tuning15組。eval-family-kind-sSEED.npz：
ordinary、reset-memory、common-initial 前綴完整 theta/query_losses/support_losses/gradients/extra。
quadratic100步，fewshot50步。
reset-memory 每個 inner step 重設 h/c 與 gate preactivation，但 theta 延續。
fewshot common-initial 使用同 seed 的 selected step initial。quadratic 的 common 與 ordinary 完全相同。

quadratic OOD dimension20 / hard(lambda .01..30) / diagonal / scale0.1 / scale10 均60步。前3用64個新任務；scale 在同128test任務乘整個loss與gradient。極端發散值仍保留；task std 以 max abs normalize 再放回，避免平方溢位。

baseline-{family}-{sgd,momentum,adam}-{zero,step-init-sSEED}.npz：
步長 grid=[.001,.003,.01,.03,.05,.1,.15,.2,.3,.5,1.]；
在 validation 原 horizon20/10 選步長，再固定延長。momentum=.9；Adam=.9/.999/1e-8。
quadratic 初始始終由各任務決定；fewshot zero 與3個 step learned initial 各自調步長。
baseline 是 inner optimization 評估，沒有新增 outer training。

analytic-fewshot-reference.npz：
known-prior posterior beta=mu+X^T(XX^T+.04I)^-1(y-Xmu)。
使用已知生成先驗 var .25、noise var .01；另存 minimum-norm pinv(X)y、query prediction/loss。
posterior mean query loss=.26749700326957054；minimum norm=.4795223364733414。

## Mechanisms

mechanisms.json/.npz：
- preprocess、gate手算、gradient零時 f<1 對非零最小點的移動。
- family×delta/gates，各 seed11、test前2任務、3步：完整微分與 detached 微分，forward一致；7座標 full FD（重算input）與 frozen FD（固定base input tape）分開核。
- permutation/rotation：4個quadratic test、seed11、20步；同步變換H/center/initial。
- history probe：狀態取同一任務0/4/11步；目前theta=.4、loss1，gradient掃[-5,5]201點；只看座標0的更新。
所有機制都由固定權重執行，0新outer更新。

## Notebook

notebooks/20261115-lstm-learned-optimizer2019.ipynb，已執行45cells/22code/16PNG。
seed73六模型，各200outer，總1200outer/72000task-inner；輸出 OUT/notebook-seed73/。
完整核心與分析函式嵌入Notebook；新資料train seed7301，validation/test仍沿固定84001/84002。
完整執行與顯示格局部刷新均已觀察 exit0；notebook-run.json 列出16張實際輸出。六個訓練格保存結果未重跑。


## 最終獨立數值與長軌跡

24模型總計12,000 outer updates／720,000 task-inner updates。完整獨立數值報告：sources/notes/20261115-twentyseventh-lstm-meta2019-peer-numerical.json，58,765組／104,583,208值通過。尾端與運算順序個案另見同base的-peer-notebook-tail.json及-peer-arithmetic-resolution.json。保留所有原始正式分數。
