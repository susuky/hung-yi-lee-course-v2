# Compression 交叉校閱

- 校閱者：math_lessons
- 日期：2026-11-10
- 講義：content/lessons/compression.json
- 全文初讀 SHA-256：376b82b089a1b6e88bd98027714d0167698011d39bee235154a1eb204c6b7781
- 最後修訂 SHA-256：ff9cca513352a5392dacacd8918e1ffdb60e114e6d0d6ea0ff04ce161c8c0aa1
- 結論：19 節全文、6 題題目／全部選項／解析、數值實驗與 19 張採用圖逐張核對通過。

## 實際閱讀範圍

完整讀取 cost、prune、distill、temperature、temperature-gradient、teacher-signals、quantization、codebook、binary-training、binary-results、depthwise、conv-cost、low-rank、rank-quality、factorized-kernels、dynamic-depth、dynamic-width、dynamic、run-and-evaluate。

experiments/compression_examples.py 全 178 行已讀；搭配 experiments/output/compression/verified-examples.json 核對運算輸出，並以閉式公式重新計算下列結果。作者的原片全段字幕閱讀紀錄由作者 production 保存；這份 peer 紀錄範圍是講義全文、程式、指定數值和採用影像。

## 蒸餾與量化

固定教師的 soft-target CE 對學生 logit z_j 的梯度為 (p_j^(T)−q_j^(T))/T；乘 T² 後為 T(p_j^(T)−q_j^(T))。與 hard-label CE 混合時，兩項的 α 和 (1−α) 權重都保留。

當 T 趨近無限，T(p−q) 趨近 [center(z)−center(t)]/C。縮放 KL 的值趨近 ||center(z)−center(t)||²/(2C)。作者已採用本次建議，把「損失極限」補成完整左式 lim(T→∞) T² KL(q^(T)||p^(T))，並定義 z/t 是學生／教師 logits；最後版本 temperature-gradient 全節已重新讀取。其餘文字維持全文初讀版本。

教師 (3,1,0)、學生 (1.5,.5,0)、T=2 的分布、未縮放梯度、乘 4 後的梯度與高溫梯度極限相符。教師分支的固定與停止梯度、學生的同溫 log-softmax、教師推論模式均說明清楚。

原圖的 16 格權重、顏色群組和四個中心逐一比對：1.3 在綠群。固定原圖字典 [-.4,.4,2.9,-4.2] 的 SSE=7.24、MSE=.4525；16 個 2-bit 索引占 4 bytes，另有 4 個 float32 字典值占 16 bytes，共 20 bytes。後續 k-means 將 1.3 重新分配的說明與固定群組示例銜接正確。Huffman 31 個索引 bits 與四群頻數一致。均勻 4-bit 的重建及 MSE=.01605 通過。

BinaryConnect 原幀表中的 deterministic/stochastic 數字與正文一致；紅色負梯度箭頭在二值位置，藍色更新路徑保存實數權重，圖說對應正確。測試時使用哪一種權重的敘述依作者已讀原論文紀錄列出，影像本身只呈現結果表。

## 卷積與矩陣分解

兩個輸入、四個輸出、3×3 filter：標準卷積 3²×2×4=72 個權重，depthwise 18 個與 pointwise 8 個合計 26 個。原幀中的通道厚度、單通道空間過濾和 1×1 混合順序相符。

無中間非線性時，等價標準卷積 W[o,i,u,v]=P[o,i]D[i,u,v]。每個輸入通道對應的 O×k² 區塊為一個外積，rank≤1；整個展開局部矩陣的 rank≤I。實驗的中間數值與輸出 (6,5,11,7) 一致。

I=64、O=128、k=3、28×28 輸出：標準 73,728 權重、57,802,752 MAC；分離卷積 8,768 權重、6,874,112 MAC。比例為 1/O+1/k²，pointwise 占分離卷積成本約 93.43%。寬度減半的 2,336 權重、1,831,424 MAC 為原分離卷積的約 26.64%；空間兩邊減半使 MAC 變成四分之一。

W 為 M×N、U 為 M×K、V 為 K×N，運算順序先 V 後 U，符合原圖。省參數的精確條件 K(M+N)<MN。1024×1024、K=64 為 12.5%；K=768 為 150%。SVD 範例 diag(4,2,1,0) 的 rank-1 平方誤差 5、保留能量 16/21，以及指定輸入的輸出誤差 4 皆通過。

## 動態計算與題目

動態深度各分類頭對相同標籤訓練，前面共享層收到後續分類頭梯度；動態寬度相同顏色連線代表共享權重。原幀呈現的共享關係與正文吻合。

早退 τ=.95/.9/.8 時，早退數 3/4/7、正確率 90%/80%/70%、平均累積成本 4.8/4.4/3.2M。6M 是完整深路徑的累積成本，計算沒有重複加上早層成本。把可加速部分 6ms 減半、其餘 4ms 維持，合計 7ms；與 Amdahl 算例一致。6 題所有正解與解析均經重新核算。

## 影像逐張閱讀

以下 16 張原片幀以原尺寸個別開啟，對照採用它們的 figure、alt 與圖說：

- 328：教師 soft target .7/.2/.1 與學生 CE。
- 486：多教師 ensemble 的平均目標。
- 667：100/10/1 經 T=100 的 softmax，約 .56/.23/.21。
- 1285：16 格量化權重、四群索引與字典。
- 1333：二值位置梯度與實數更新路徑。
- 1408：BinaryConnect 錯誤率表與特徵圖。
- 1850：兩通道、四組標準 filter、72 個權重。
- 1980：兩個單通道 depthwise filter。
- 2124：18 個 depthwise 權重加 8 個 pointwise 權重。
- 2295：k²I+IO 相對 k²IO 的成本比例。
- 2495：N→K→M 的兩個線性變換與矩陣形狀。
- 2681：局部 18 維輸入分兩組 9 維，兩個中間值共享給各輸出。
- 2855：裝置與電量對應運算預算。
- 3022：多出口分類頭及共同損失。
- 3148：不同寬度共用藍／紅／綠連線。
- 3248：簡單輸入提早退出，較難輸入繼續運算。

路徑規則：assets/frames/xrlbLPaq_Og/frame-SSSSSS.webp。

另逐張開啟 assets/slides/ml2021-tiny-v7/page-006.webp、page-007.webp、page-009.webp，確認剪枝／微調循環、零散權重和整個神經元移除的圖說。

## 結案

唯一文字修訂為縮放 KL 的完整極限左式，已重讀最後版本確認。數學、數值與採用圖說均通過。本次 peer 未改動作者檔案。
