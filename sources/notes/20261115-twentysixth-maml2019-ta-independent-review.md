# MAML 2019：2020 TA 與 HW13 獨立來源互審

來源核讀已完成。這份紀錄涵蓋 79 頁 PDF、23 張 PPT、1 則 speaker note，以及原始 regression Notebook 全部 25 格（13 格程式）；79 張來源原頁與 1 張 Notebook 輸出已逐張原尺寸閱讀。這次核讀沒有啟動訓練，也沒有改動作者模型、資料或正文。作者正在完成的 HW13 段落，會在固定後另做逐句對照。

## 作業年度與來源

2019 春季官方課表的 4/25 列把 Seq2seq、Meta Learning 與 **HW6: RNN** 放在同列。2020 春季的 **HW13** 才連到這次的 Meta 1／Meta 2 Notebook、12 頁作業投影片與 56 頁 More about Meta。正文採「2020 HW13 跨年延伸」的來源關係。

- [2019 官方課表](https://speech.ee.ntu.edu.tw/~hylee/ml/2019-spring.php)
- [2020 官方課表](https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php)
- [HW13 作業投影片](https://docs.google.com/presentation/d/1nqZBCsDWbq-a892py5LoqESNkUCRMFvIc_q2iaAxD_w/edit?usp=sharing)
- [More about Meta](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML2020/Meta_learning_and_more.pdf)
- [原始 regression Notebook](https://colab.research.google.com/drive/1MFJwRdOTefd6UOYRsNjdc7BWuB7Qe3lY)

已讀的本地來源與逐張原圖路徑均列在同名 JSON。兩份課表的紀錄範圍是相關可見列及其連結，解析時排除了 HTML 註解。

## 四題要求逐頁對照

| 題目 | 原頁 | 核對結果 |
| --- | --- | --- |
| Report 1 | HW13 p.5、12 | classification 與 regression 都改成一階 MAML；分類回報 5-way 1-shot Omniglot testing accuracy。 |
| Report 2 | p.6、12 | classification 的 inner loop 改成五步 Adagrad，採二階 MAML；畫 outer updates 對 accuracy，並回報 testing accuracy。 |
| Report 3 | p.7 | 選用另一項 MAML++ tip，解釋程式與實驗；TA 已實作項目依現存程式判讀。 |
| Report 4 | p.8–12 | 5-way 1-shot Omniglot 的 Reptile，訓練與測試腳本都接受資料／模型路徑參數。 |

第 9 頁的模型檔名有兩種原文：上方寫 model_學號.bin，後面的 PATH_TO_MODEL 範例寫 model.bin。若正文談歷史提交規格，應保留這個差異；本次可執行實驗則按實際程式的檔名說明。

## 原始 regression Notebook 的實際更新

程式建立 1–40–40–1 ReLU 網路，生成 500,000 個十點正弦任務。meta-batch 為 10；一個 epoch 有 50,000 次 outer updates。每個任務隨機拆成五點 support 與五點 query，做一步學習率 .01 的可微分 SGD，再以十個 query MSE 的平均更新初始化；outer optimizer 是 Adam .001。

pretraining 基準逐任務在兩組五點資料上各做一次 Adam .001。測試階段的設定如下：

| 對象 | 測試適應資料 | 更新方式 | optimizer 狀態 |
| --- | --- | --- | --- |
| MAML | 同一任務十點 | SGD .001 | deepcopy 模型後新建 optimizer |
| pretrain | 同一任務十點 | Adam .001 | 沿用訓練時 pretrain_optim 的 moments |

cell 19 的保存數字 .3323650658130646 與 2.0638670921325684，來自各次更新前的 forward；程式在 step 之後才列印該 loss 物件。這是圖文解說需要標明的取值時間。

cell 24 的原 PNG 已核讀：圖例有三個 tune(disjoint) 與三個 pretrain；cell 23 請讀者重複執行更新和繪圖。所有 code cell 的 execution_count 都是 null。圖說可寫「重複執行適應與繪圖格後的示範曲線」，每次執行 cell 19 各走一步。保存檔沒有列出每條線的完整執行履歷。

## 五步 Adagrad 的微分

令 g_t 是當步 support gradient，s_t = s_(t−1) + g_t²。更新中的分母依賴 s_t，因此 outer gradient 同時沿兩條路徑回到初始化：一條穿過 g_t，另一條穿過累積量 s_t。

以任意逐元素分母 D(s) 表示更新，令 J_t = dθ_t/dφ、S_t = ds_t/dφ、G_t = H_t J_(t−1)，則：

```text
J_0 = I, S_0 = 0
S_t = S_(t−1) + 2 diag(g_t) G_t
J_t = J_(t−1) − α diag(1/D(s_t)) G_t
      + α diag(g_t D'(s_t)/D(s_t)^2) S_t
outer gradient = J_5ᵀ grad L_Q(θ_5)
```

把 s_t detach 會刪掉最後一項。作業沒有指定 epsilon 的位置；sqrt(s)+epsilon 與 sqrt(s+epsilon) 的導數應按實作分別處理。上述是獨立符號核對，本次沒有追加數值實驗。

## BN 與分類手把手投影片

Meta 2 與 MAML++ p.3–6 的全文判讀沿用 Transfer 已完成的獨立報告：

`sources/notes/20261115-twentysixth-hw13-maml-plus-independent-review.json`

其實際程式包含 BN affine fast weights 的 inner updates，使用每次 forward 的 batch statistics。現存碼沒有按 inner step 分開的 BNWB 參數組，也沒有 BNRS running statistics。正文可精確說明已做的 affine adaptation，再介紹 MAML++ 的每步版本。

classification tutorial 第 6 頁右上複製原論文 Eq.(3)，印刷式少了負號；下方卻配合 gradient descent。正確最小化式應寫負對數概似，分類程式的 cross_entropy 也採此方向。作者已收到並確認會在原論文與程式段說明。第 11 頁是實際設定：5-way／1-shot、inner step 1、inner lr .4、outer lr .001、meta-batch 32、40 epochs。第 9 頁的 meta-batch 4 是概念示意。

## 56 頁補充講稿的使用方式

這份講稿提供可學習對象與方法地圖：初始化、embedding、optimizer、Meta-SGD、MAML++、iMAML、closed-form head，以及 metric／hybrid／Bayesian 方法。本文的原論文深讀範圍由作者另行記錄；這份來源互審對上述地圖的依據是 TA 原頁。

並列 iMAML 圖時要對齊符號：原課圖常把初始化寫成 φ、任務參數寫成 θ；iMAML 圖採 θ 作初始化、φ 作適應後參數。按角色解釋後，兩張圖的內外層關係就能接起來。

## 後續對照

作者預計在 `original-regression-notebook` 與 HW13 相關段落寫入上述條件。固定後將補記各 section 的實際文字與圖說結果；這份報告的目前狀態是來源核讀通過。

## 固定作者稿核對

已全文核對 part07 的10節。來源條件、原 Notebook 更新規則與分類負號皆一致。tutorial p11 的圖說已改為圖上訓練一步／40 epochs，評估三步精確歸於 meta2 程式；finalizer exit 0 後已 fresh 核讀。此項通過。
