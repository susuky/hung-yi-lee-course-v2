# 本輪實作講義閱讀與核對紀錄

日期：2026-11-10（台灣時間）

## 已完整整理的原片

| 講義 | 影片 | 全文來源 | 候選原幀 | 正文原幀 |
|---|---|---|---:|---:|
| 多 GPU 訓練 | mpuRca2UZtI | 創作者字幕 1,605 段，含課後問答，00:00–54:55 | 27 | 18 |
| RAG 作業實作 | AyQuAm8p7Wc | 本機 ASR 124 段與兩段區間重讀，00:00–1:02:26 | 31 | 17 |
| PyTorch 訓練迴圈 | saZUcwonxwU | 本機 ASR 77 段與自動微分區間重讀，00:00–35:32 | 27 | 17 |
| 正交投影四部 | CbMP9huI5tQ、CA9G35EDIgc、MwfwhmvRrqg、fIpR9PTYapU | 本機 ASR 共233段，另53段區間重讀 | 75 | 31 |

RAG、PyTorch 與四支線性代數原片的公開字幕查核結果維持 no_public_subtitle。本機轉錄另以 local_asr 保存，逐段讀完並對照投影片後才設 reviewed。

## 多 GPU 訓練

完整閱讀創作者字幕，檢視27張候選原片幀；18張放入正文。重算8B參數在16 bytes/parameter訓練狀態配置下的128 GB，以及4卡、8卡各ZeRO階段的每卡常駐狀態。正文把activations、通訊buffer與暫時聚合權重列在公式的適用範圍旁。

FlashAttention的搬運位置依原始論文修正為GPU內的HBM與SRAM。Offload實驗保留原投影片的GPU數、容量與秒數，正文比較時固定模型、序列長度與batch條件。

- 原始論文：https://arxiv.org/abs/2205.14135
- DeepSpeed ZeRO：https://www.deepspeed.ai/tutorials/zero/

## RAG 作業實作

完整讀取23頁官方PDF、36個notebook cells，以及整片124段音訊轉錄。14:15–15:05、21:25–22:17兩段在第一次轉錄中出現重複詞，使用原音訊另做區間重讀，補回公開／隱藏資料與分數例子。

重讀補入正文：

- 生成固定使用unsloth/gemma-3-4b-it，作業使用開源模型的規則。
- 成功提交2分、公開四級最多4分、隱藏四級最多4分；0.43/0.27對應9分。
- 更新知識庫、重建檢索索引與生成模型權重的工作分配。

數值程式 experiments/rag_retrieval_core.py 已執行成功。核對切塊邊界、stable ID、重複ID去重、缺席排名0分、RRF完整精度排序、餘弦相似度與作業平均分數。

- RRF預設順序：c1、c5、c4、c3、c2。
- 蘋果／香蕉餘弦相似度：約0.9986707093。
- 蘋果／汽車餘弦相似度：約0.6580123726。
- 30全對、5部分正確、5未知、10錯誤的50題平均：0.45。

詳見 sources/notes/rag-asr-review.json。

## PyTorch 訓練迴圈

完整讀取49頁官方PDF、整片77段音訊轉錄；02:05–02:50另做區間重讀，核對自動微分以及模型、loss、optimizer的銜接。補入圖片按需讀取、num_workers與batch_size、Windows主程式啟動方式。

experiments/pytorch_training_loop.py 在CPU環境實際執行：

- 240筆固定生成的二維資料；train/validation/test分別160/40/40。
- 2→16→2模型，82個可學習參數。
- SGD learning rate 0.15，batch size 32，40 epochs。
- validation loss由0.8746335268降至0.1047152340，最佳epoch為40。
- 此次合成測試資料的loss為0.0398753576，accuracy為40/40。
- 保存最佳state_dict並重新載入後，logits一致性檢查通過。

實際結果與權重在 experiments/output/pytorch-demo.json、pytorch-demo.pt。詳見 sources/notes/pytorch-asr-review.json。

## 正交投影

全文與逐頁圖讀完官方35頁PDF，讀完4支原片，共233段ASR；辨識空段另重讀53段。檢視75張候選原幀，正文放入31張與1張官方PDF頁。

數值程式 experiments/orthogonal_projection.py 已執行成功，結果在 experiments/output/orthogonal-projection.json。檢查包括：

- (4,1)投到span((2,1))得到(3.6,1.8)，距離sqrt(0.8)。
- (1,3,4)投到x₁−x₂+2x₃=0得到(0,4,2)，殘差(1,−1,2)。
- P對稱、P²=P，以及沿子空間移動後的畢氏距離分解。
- 三點回歸係數(7/6,1/2)、平方誤差總和1/6。
- 原片零件重量的完整係數，x=2.65預測2.0286842105263148。
- 原片二次曲線係數(101.0023790642,29.7660586836,−16.1062648692)。
- 相依欄多解時的最小範數係數。
- x只有0和1時，x²=x，二次設計矩陣rank為2。

正文逐項處理來源中的條件與數值精度：

- (CᵀC)⁻¹的尺寸是k×k。
- 一般S的S∩S⊥至多含0；S含0才等於{0}。
- 二次設計矩陣需至少三種不同x值才能有三個獨立欄。
- 零件預測保留完整精度與投影片三位小數係數的差別。

各片範圍、圖片與重讀路徑詳見 sources/notes/root-projection-reading.json。

## 進度資料

sources/production/root-practice.json 與 sources/production/root-projection.json 記錄實際完成影片。每個complete項目都有完整讀取的來源檔、正文使用的原片圖、ready講義與覆核結果。

互動顯示及手機驗收由對應的 .qa 報告保存；最後數字以重新執行 scripts/build_site.py --strict 後的 data/build-report.json 與 data/production.json 為準。
