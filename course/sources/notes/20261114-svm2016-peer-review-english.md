# 20261114 SVM 2016：english_deep_learning 互審

審查者：english_deep_learning  
草稿：sources/notes/svm2016-20261114-svm-draft.json  
作者：foundations_2016  
狀態：內容審查通過；27節、30題、程式流程與全部修正已讀回確認。

## 審查內容

完整閱讀27節正文與30題。對照 experiments/output/svm-2016/results.json 的loss數值、C比較、對偶係數、subgradient逐步結果、XOR、tanh Gram、RBF級數、12組搜尋、選中模型與outlier輸出。

逐張看原尺寸：

- 原片 frame-000630.webp：Logistic曲線除以ln 2，公式本體未除。
- 原片 frame-001280.webp：原課regularizer寫λ‖w‖₂；正文改用平方L2並明示慣例。
- 原片 frame-003194.webp：距離展開的各範數漏印平方；正文採平方距離。
- 原片 frame-003708.webp：structured object／Mercer與兩段音訊對齊示意。
- 四張實算圖 loss-curves、linear-support、xor-kernel、rbf-gamma：軸、標籤、曲線、support圈與資料結果相符。

另讀官方 scikit-learn 1.9.1 的 SVC primal/dual、kernel與係數定義，以及 LIBSVM FAQ 的sigmoid kernel段落：

- https://scikit-learn.org/stable/modules/svm.html#mathematical-formulation
- https://scikit-learn.org/stable/modules/svm.html#kernel-functions
- https://www.csie.ntu.edu.tw/~cjlin/libsvm/faq.html

## 已確認的推導

- 平均hinge的λ與加總形式C，對應C=1/(λN)。
- w0=0、λ=1、η=0.2的更新0→0.3→0.54→0.532及每一步目標值。
- C=0.1時w=0.5、四點皆support；C=1時w=1、內側兩點α=0.5。
- support vector的最優係數與單步active mask分別按定義解釋，包含margin=1且hinge=0的support。
- 二次映射的√2交叉項、XOR的wφ=(0,1/√2,0)、顯式／kernel分數一致。
- RBF無限級數與數值誤差，tanh(1,2)矩陣的負特徵值。
- 80／40／40切分、只在訓練資料擬合scaler、驗證選C=0.1/gamma=3，以同一80筆訓練資料重建模型後測試39/40。
- 右側錯標點x=10使C=1最優解轉為w≈0,b=−1，hinge總和4。

## 交作者修正（已確認全部套用）

1. 第18題的顯式內積分項要改為9＋48＋64＝121。原解答9＋96＋16雖合計121，但各特徵乘積錯置。
2. frame-003708的alt目前稱「列出對稱與正半定條件、序列、樹」，畫面實際只有structured object/Mercer與音訊對齊；改成可見內容。
3. frame-003194圖說把「三個範數位置」改為「圖中各個範數」。畫面有五處出現，涉及三種範數。
4. step-example與reproduce的筆記本連結名稱不同，統一成實際交付檔。
5. 「雙對偶」統一改為「對偶」。
6. 第26題正解選項改成「梯度為−yx，會隨特徵尺度放大」，直接對齊解答的chain rule。

其他正文與練習的核心數學判斷通過；本審查未執行共用build或修改正式檔。

## 程式流程補查

已完整讀 experiments/svm_2016.py。資料切成80／40／40；scaler只fit訓練集；12組選擇只看驗證集；測試只在選參數之後讀取。程式在選出參數後對同一80筆訓練資料重新fit一次，數值與資料使用正確；已請作者把「保留已訓練模型／no refit」改成精確描述：以原80筆重建模型，沒有把驗證資料併入重訓。

## 最終讀回

已確認第18題改為9＋48＋64；第26題寫明−yx；筆記本連結統一；「雙對偶」已改為「對偶」；RBF圖說改為「各個範數」；3708秒alt按畫面寫structured object、Mercer理論與語音對齊。驗證段落與selection_rule明寫使用原80筆重建，沒有合併驗證集。內容審查通過，可交root正式合併與頁面檢視。

## Notebook 收尾覆核

已讀兩篇 Notebook 的全部說明與保存輸出。SVM 原三步範例印出初始加三次結果後，還會多做一次未印出的更新；作者已加入 if step<3，重跑11個code cells。修正版程式與輸出已讀回，cell結束停在w=0.532。Structured的9個code cells所列結果也與已審講義一致。
