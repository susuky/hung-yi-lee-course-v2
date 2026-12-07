# 十條路線實作題

Python 3.10 或以上。全部程式只使用標準庫，資料直接包含於檔案中。

在此資料夾執行 python foundations.py，可將輸出另存為 result.json。每份 starter 都可直接執行，再按任務修改與比較。coding-agent.py 內的 quote() 刻意保留錯誤；它的測試結果就是修復起點。

每題以附列的 100 分規準檢查提交成果。

## 從梯度到泛化：完成線性回歸實驗

程式：foundations.py

用固定的 61 筆資料完成回歸實驗，找出穩定的學習率，並用保留資料判斷模型表現。

1. 執行 foundations.py，保留原始結果。手算第一步的兩個梯度與參數更新。
2. 用有限差分核對解析梯度，保留相同資料切分，比較 0.01、0.05、0.5 三個學習率。
3. 加入訓練平均值預測基準；比較基準與模型的測試 MSE，說明發散或收斂的原因。

### 交付

- 修改後程式與三組參數的 JSON 結果
- 第一步梯度推導與有限差分誤差
- 含基準、train/test MSE 的結果表與結論

### 評分

- 解析梯度與有限差分最大誤差小於 1e-5，更新使用同一組舊參數：30 分
- 穩定設定的 test MSE 小於 0.02，明顯優於平均值基準：30 分
- 三個學習率均保留結果，能用數值解釋發散：25 分
- 相同資料、參數與命令可重現結果：15 分

## 用 PageRank 檢驗矩陣方向與收斂

程式：linear-algebra.py

把五節點有向圖寫成轉移矩陣，正確處理沒有外連的節點，再比較不同 damping 對排名與收斂的影響。

1. 從程式的 EDGES 建立 column-stochastic 矩陣；手算均勻初始向量的一次更新。
2. 執行 linear-algebra.py，比較 damping = 0.5、0.85、0.95 的排名與迭代數。
3. 新增一條邊並預測排名變化，再執行驗證。保留修改前後的矩陣與結果。

### 交付

- 轉移矩陣、手算一次更新與程式核對
- 三個 damping 的排名、迭代數與殘差表
- 新增邊的預測、觀察與解釋

### 評分

- 每一欄和為 1，dangling node 的機率分配正確：30 分
- 手算一次更新與程式各分量誤差小於 1e-10：25 分
- 三種設定的排名和為 1，L1 固定點殘差小於 1e-8：25 分
- 新增邊的比較保留控制條件並解釋傳播效應：20 分

## 算出本機推論的記憶體上限

程式：local-llm.py

依題目給定的 3B 參數、32 層與 8 GiB 容量，計算權重和 KV cache 的預算，選出可容納的 context 與 batch。

1. 執行 local-llm.py；從 K、V 的張量形狀推導每 token 的 cache bytes。
2. 比較 8 個與 32 個 KV heads、batch 1 與 4、context 4096 與 16384。手算其中兩列。
3. 將權重改成 8-bit、KV 改成 1 byte 各做一次受控比較；保留 1.5 GiB 的題目預留空間，解出最大 context。

### 交付

- KV cache 公式、單位與兩列手算
- 原設定及兩個消融的容量表
- 8 GiB 下選定的 context/batch 與預留空間說明

### 評分

- 公式含 K/V 的 2 倍、層數、KV heads、head dimension、bytes、context 與 batch：30 分
- GiB 換算及兩列手算與程式一致：25 分
- GQA/MHA 與量化消融每次只改一個變因：25 分
- 選定設定總預算不超過 8 GiB，明列 1.5 GiB 預留假設：20 分

## 選出可重現的小模型訓練設定

程式：train-small-model.py

在固定的 240/60 train/validation 切分上，訓練 logistic regression，根據 validation log loss 選擇正則化設定。

1. 執行 train-small-model.py，檢查前向、loss、梯度與參數更新的關係。
2. 比較 L2 = 0、0.01、1，保留相同 seed、epoch 與 learning rate。
3. 用 validation log loss 選擇設定；再換三個 seed 重跑，回報平均值與範圍。補上一個全零特徵基準。

### 交付

- 三組 L2 的 train/validation 指標表
- 三個新 seed 的重跑結果與基準
- 選擇理由與一項下一步可驗證假設

### 評分

- 資料切分固定，validation 資料未參與梯度更新：25 分
- 原始 seed 的最佳設定 validation accuracy 至少 0.85：25 分
- 用 log loss 選擇並保留全部消融結果及權重：25 分
- 三個 seed、基準與平均/範圍皆可重現：25 分

## 用測試驅動 Agent 修復一個函式

程式：coding-agent.py

starter 的 quote() 有刻意保留的錯誤。依檔頭契約修復它，讓測試回饋引導修改，並保存每一輪觀察。

1. 執行 coding-agent.py，逐項閱讀失敗案例；將金額單位、折扣門檻、運費及非法輸入整理成可檢驗規則。
2. 修改 quote()，保持 CASES 的既有期望值。記錄每一輪的假設、修改與通過數。
3. 新增至少四個邊界案例，包含重複商品、大數金額、門檻前一分與零數量混合；用整數算式處理折扣。

### 交付

- 修復後程式與原始九個案例的全通結果
- 至少四個新增案例與期望值推導
- 逐輪修復紀錄與最後的契約核對

### 評分

- 原始九個案例全部通過，未更改期望值：35 分
- 新增四個邊界案例可揭露不同錯誤：25 分
- 金額保持整數，負值驗證與門檻順序符合契約：25 分
- 迭代紀錄能追溯測試、假設與修改：15 分

## 量測噪聲估計誤差如何被放大

程式：generation.py

從 diffusion 前向公式重建 x0，驗證不同時間步的噪聲估計誤差放大量，並比較兩種 beta 排程。

1. 執行 generation.py，核對使用真實 epsilon 時的重建誤差。推導 epsilon_hat = epsilon + delta 導致的 x0 誤差。
2. 比較第 1、50、200、1000 步的 Monte Carlo MSE 與理論值。將噪聲估計標準差加倍重跑。
3. 新增一個常數 beta 排程；固定 seed 與樣本數，比較 alpha_bar 及重建誤差。

### 交付

- x0 誤差公式與期望平方誤差推導
- 兩個噪聲尺度、兩種排程的結果表
- 高噪聲時間步的觀察與參數化解釋

### 評分

- 正確推導 MSE = (1-alpha_bar)/alpha_bar × Var(delta)：30 分
- 真實 epsilon 的重建 MSE 小於 1e-20：20 分
- Monte Carlo 與理論值相對差小於 15%，加倍標準差得到約四倍 MSE：30 分
- 排程比較固定 seed/樣本數並保留所有觀察：20 分

## 找出 CTC greedy decoding 的反例

程式：speech.py

在三步 CTC lattice 上，比較最可能路徑與最可能文字，實作小型 prefix beam search 並以窮舉結果驗證。

1. 執行 speech.py，手算空字串與字串 a 的總機率，說明 greedy 與最佳文字為何不同。
2. 實作 prefix beam search，區分以 blank 與非 blank 結尾的 prefix 機率；beam width 從 1 增至 10。
3. 新增 a_a、aaa 與多字元案例；在最多六步的小 lattice 上，用 exact() 核對文字與機率。

### 交付

- 兩個字串的機率計算與 CER 比較
- prefix beam search 程式與不同 beam width 的結果
- 重複字元、blank、空輸出的測試

### 評分

- 先合併連續重複、再移除 blank，a_a 得到 aa：25 分
- 手算字串機率與 exact() 誤差小於 1e-10：25 分
- 足夠 beam width 下前六步案例與窮舉最佳文字一致：30 分
- CER 與空字串測試完整，能指出 greedy 的錯誤來源：20 分

## 用 Bellman 解檢查 Q-learning

程式：reinforcement.py

在有 20% 反向動作機率的五狀態鏈上，用 value iteration 建立參照，再檢查 Q-learning 的政策與學習變異。

1. 執行 reinforcement.py，手算 goal 前一個狀態的一次 Bellman 更新。
2. 比較三個 seed 的 Q 值與政策；新增 epsilon = 0、0.15、0.4 三組設定，固定訓練回合。
3. 用各政策的實際轉移矩陣做 policy evaluation，回報初始狀態價值與 optimal value 的差。

### 交付

- Bellman 更新手算與殘差
- 三個 seed × 三種探索率的 Q/政策表
- 政策價值、差距與探索策略結論

### 評分

- terminal value 與轉移獎勵設定正確，Bellman 殘差小於 1e-8：25 分
- Q-learning target 不跨 terminal bootstrap：25 分
- 九組結果使用固定回合且完整保留：25 分
- 以政策價值衡量差距，清楚區分單次觀察與跨 seed 趨勢：25 分

## 由節點分析驗證戴維寧等效

程式：circuits.py

對題目給定的兩節點電路求解，再以戴維寧等效預測負載電壓與最大功率點。

1. 依 circuits.py 檔頭的接線寫出兩條 KCL 方程，手算 RL = 1000 ohm 的 VA、VB。
2. 以開路電壓與獨立電壓源歸零求 Vth、Rth；比較節點解與等效解。
3. 掃描六個負載，計算各電阻耗散與電源供應功率，核對最大功率點。

### 交付

- 電路接線、KCL 方程與一組手算
- Vth/Rth 推導與兩種解法比較
- 六個負載的功率表與守恆殘差

### 評分

- KCL 方程與手算電壓正確，電流方向一致：30 分
- 得到 Vth = 8 V、Rth = 1166.6667 ohm：25 分
- KCL 最大殘差小於 1e-10 A，功率誤差小於 1e-10 W：25 分
- 最大功率出現在 RL = Rth，說明負載變化的影響：20 分

## 用分布轉移揭露捷徑特徵

程式：research-engineering.py

比較使用全部特徵與只用穩定訊號的模型。以十個 paired seeds 判斷分布轉移下的改善，寫出可重現的決策紀錄。

1. 執行 research-engineering.py；畫出 train、IID evaluation 與 shifted evaluation 的資料生成關係。
2. 保留十個 seeds、相同訓練設定，回報兩模型在 IID 與 shifted 資料上的表現及 paired 差值。
3. 用 seed 為重抽樣單位計算 95% bootstrap 區間；新增一個介於兩端的轉移強度，預先寫下預測後再實驗。

### 交付

- 資料生成假設、切分與實驗設定表
- 十個 paired seeds 的完整結果與區間
- 新轉移強度的預測/觀察與部署決策

### 評分

- 能指出 shortcut 相關方向的改變，資料未跨 split 重複：25 分
- 比較使用相同 seeds，完整保留每次結果：25 分
- bootstrap 以 seed 為單位，paired 差值與區間正確：25 分
- 決策同時引用 IID、shift 與新實驗證據，附可重跑命令：25 分
