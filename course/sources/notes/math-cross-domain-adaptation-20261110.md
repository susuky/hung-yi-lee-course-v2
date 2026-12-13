# Domain Adaptation 交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
講義：content/lessons/domain-adaptation.json  
覆核版本 SHA-256：455d001852399f1de8c8813d2a21ee5dc633e976b2ebfb3aaa2818f38f77bb38  
結論：通過。15 節全文、6 題與解析、16 張採用原片影格逐張核對；無待修正數學或圖說。

## 實際閱讀範圍

- sources/transcripts/Mnk_oUrgppM.zh-TW.json：作者繁體中文字幕 913 / 913 段，1.86–2070.69 秒。依 1–250、251–375、376–500、501–650、651–800、801–913 分段完整閱讀。
- sources/text/ml2021-da-v6.json：PDF 全 16 頁；第 15–16 頁另以完整輸出重讀，補齊前次輸出截斷。
- content/lessons/domain-adaptation.json：15 節、6 題選項與解析全文。
- experiments/domain_adaptation_examples.py：190 行全文，確認目標、梯度、機率、資料分組、有限差分及實驗輸出相互一致。
- DANN 原論文第 3.2 節 Proxy Distance 與 GRL 段落：來源與目標分別標 0 / 1、PAD=2(1−2ε)、前向恆等與反向負號。
  https://jmlr.org/papers/volume17/15-239/15-239.pdf
- TTT 原論文第 2 節 Eq. (2)、Eq. (3) 及緊接的 Online Test-Time Training 段落：訓練時三組參數共同更新；基本測試時版本只更新共享特徵參數 θe，兩個分支固定。Standard 每筆從訓練後狀態開始、online 延續上一筆狀態。
  https://arxiv.org/html/1909.13231v3

## 原片影格

以下全部另以原尺寸逐張開啟；路徑前綴為 assets/frames/Mnk_oUrgppM/：

- frame-000125.webp：99.5% / 57.5% 是兩組測試外觀下的分類準確率。
- frame-000335.webp：外觀、類別比例、標籤規則三類改變；底部同一圖形標 0 與 1。
- frame-000446.webp：少量有標籤 target 可提供分類損失。
- frame-000533.webp：大量無標籤 target 與少量有標籤 target 的資訊差異。
- frame-000646.webp：共用 feature extractor，移除顏色等來源特徵。
- frame-000823.webp：藍 source / 紅 target 特徵分布；caption 未把降維圖當定量證據。
- frame-000873.webp：F 接分類頭 C 與 domain 頭 D 的兩條訊號。
- frame-001130.webp：三組參數目標 L、Ld、L−Ld；正文 λ 為明確補充的可調係數。
- frame-001006.webp：全零特徵同時使任務與領域分類失去線索。
- frame-001298.webp：四組 source-only / proposed / train-on-target 數值逐格核對；SVHN→MNIST 原圖確印 29.3%。
- frame-001525.webp：右圖偏好來自群集假設，target 密集區留在邊界兩側。
- frame-001580.webp：小熵與大熵機率分布，正文以反例區分機率尖銳度與幾何距離。
- frame-001698.webp：實線 source、虛線 target；兩種 open-set 的集合關係不同，universal 以問號表示未知重疊。
- frame-001918.webp：少量無標籤 target 的 TTT 位置，旋轉任務由原論文補充。
- frame-002044.webp：多來源與單來源 domain generalization 都將測試風格整個留出。
- frame-002060.webp：四種 target 資訊可用條件；正文依可用資料比較方法。

## 獨立數值驗算

我另外由公式建立計算，未引用作者程式內已算好的常數。輸出：
sources/notes/math-cross-domain-numerics-20261110.json

- DANN scalar 例：分類損失 0.3132616875、domain BCE 0.5217385140。
- F 的分類梯度 −0.2689414214、domain 梯度 −0.09913295449；λ=0.5 時總梯度 −0.219374944126。
- 中央有限差分 −0.219374944072，與解析梯度相符。D 自身仍沿 domain loss 的下降方向更新，GRL 只改傳到 F 的方向。
- 固定 D、交換特徵、重新訓練 D、特徵重合的四組 BCE：0.018149928、4.018149928、0.018149928、0.693147181。
- 四組實驗補回差距比例：57.9430%、66.1485%、29.4643%、56.6680%。首組為 24 個百分點 / 41.42 個百分點；第三組重算約 29.5%，caption 已交代原圖值。
- 8/2 對 2/8 的 probe：accuracy 0.8、error 0.2、PAD 1.2、最佳分箱 BCE 0.500402424。
- H(0.55,0.45)=0.688138814；H(0.9,0.1)=0.325082973。
- 固定 x=1、邊界 x=0，logit slope 1→4：entropy 0.582203109→0.090094768，幾何距離保持 1。
- 類別對應反轉例：H(0.99,0.01)=0.056001534，兩個世界具有相同觀測 feature/domain 分布但 target 正確率不同。
- 10 類均勻分類與 2 領域均衡分類的常數最佳損失分別為 ln 10、ln 2。

## 公式與設定核對

- domain 損失將 source 與 target 各自平均後各給 1/2 權重；只有樣本數相等才等於直接合併平均。
- F 最小化分類損失減 λ 倍 domain 損失，C 與 D 各最小化自己的任務；三者更新式與實驗一致。
- 固定 D 的翻反結果、D 重新適應結果、重新訓練的 held-out probe 分開計算；probe 的方向選擇在驗證資料完成。
- MCD 的兩分類器差異先放大、再更新 F 縮小，同時保留 source 分類目標；L1 平均定義一致。
- 類別比例不同時，精確類別特徵可同時讓 task 準確、domain 可分，正文例子正確。
- partial、兩種 open-set、universal 的條件與原圖一致。
- TTT 兩個 head 固定／shared F 更新，standard reset 與 online 沿用均符合 Eq. (3) 與接續原文。

## 文句與渲染

曾提出四處將「記錄／留下」改成直接解釋讀者要比較什麼；作者已修訂至上述 SHA。official_catalog 另通過 136 式 KaTeX 與 HTML 公式保留、來源路徑及站內連結檢查，報告 .qa/batch3-reference-math-audit.json。
