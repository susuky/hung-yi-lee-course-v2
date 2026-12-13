# WGAN 來源閱讀與作者校閱

日期：2026-11-11
成品：content/lessons/gan-wasserstein.json

## 已讀來源

- sources/transcripts/jNY1WBb8l4U.zh-TW.json：1099段作者字幕，逐段讀完第1–400、401–800、801–1099段，00:01.89–41:44.85。
- sources/notes/author-math-gan-tail-jNY1WBb8l4U.txt：98段既有ASR全文，41:20–46:38.72；全片46:39.98。尾段學生問題部分辨識破碎，教師在2657.32–2674.48秒重述問題，因此正文依重述與回答整理舊假圖、D暖啟動及距離定義。
- sources/text/ml2021-gan-v10.json：第31–47頁；另看28–30頁銜接。主課第32–47頁原幀均與文字對照。
- sources/papers/gan-1406.2661v1-text.json：第3–5頁，非飽和目標、Algorithm 1、D*及JS推導。
- sources/papers/wgan-arjovsky17a-text.json：第1–5頁，分布距離、平行線、W1對偶、critic與clipping。
- sources/papers/wgan-gp-1704.00028v3-text.json：第1–5頁，最適critic性質、抽樣GP、雙側懲罰、Algorithm 1與BatchNorm。
- sources/papers/spectral-normalization-1802.05957v1-text.json：第2–4頁，Lipschitz定義、算子範數、逐層上界、power iteration。

## 原幀與圖

- 4張既有接觸表全看。
- 本文18張原幀逐張開啟原尺寸：177、416、688、734、861、947、1017、1287、1378、1667、1796、1847、2019、2149、2324、2394、2445、2498秒。
- 兩張實算圖逐張查看：assets/diagrams/gan/transport-plans.png、distance-and-penalty.png。
- 20張引用圖片皆存在，20個不同路徑；27節ID無重複，18題答案索引可讀。

## 編輯決定

- 以G靠近一步時的訓練訊號開篇，再接分布、取樣、最佳D、JS平臺、OT與critic。原片的min-max、f-GAN、眼睛演化比喻與尾段問答都保留其教學重點；眼睛比喻只用來說明連續中間步驟。
- 固定JS為兩個KL的等權平均，使用自然對數；V*=-log4+2JS。兩批平均BCE與合併平均BCE的倍率就近說明。
- D*的等類別權重與一般類別先驗分開寫公式；有限且未訓練好的D用常數0.2算例呈現。
- 第46頁原片最後一句英文forces方向寫反，圖旁直接更正為prevents。critic的常數平移與斜率放大分別用數字說明。
- clipping使用20×20全0.1矩陣例子：範數2、兩層4。
- GP使用真點0/假點2、λ=10：最佳斜率幅度1.1，raw gap2.2、加權penalty0.1、regularized maximum2.1、真W1為2。
- GP輸入梯度需create_graph；正文數字為penalty4.9、對w梯度14、加上資料項後16。BatchNorm的跨樣本依賴與原論文critic省略BN就近說明。
- SN以完整線性算子、1-Lipschitz activation、逐層串接為條件；I+diag(0.75,1)範數2提供殘差例子。
- 重跑既有game_and_transport與regularizers_and_discrete兩組函式：30項數值檢查全過，沒有重跑兩組3000步訓練。
- experiments/math_gan_examples.py移除既有hashlib、script/results雜湊輸出；results.json移除對應舊欄位，數值內容保留。

## 整合狀態

正文作者校閱完成。ready候選可交root做另一位內容覆核、路線整合與瀏覽器驗收。此檔不聲稱已完成桌機/手機檢查。


## 同行覆核
Root 全文覆核27節、18題與全部關鍵公式、搬運例、GP例及尾段問答，未發現需改動內容；講義已設為 ready。網站整合與瀏覽器閱讀檢查由 root 執行。
