# Gated RNN / Sequence Generation 2017：完整互審

狀態：**passed**。審閱者：/root/resume_transfer_peer_rl18。

## 已讀與已看

66 節正文、66 題及所有題解、53 格 Notebook（26 格執行程式）全部讀完。原片 119:51.545 的 247 段 ASR 與 21 段局部重聽共 342 cues 已逐段對照；官稿 58 + 8 頁、TA 53 頁、九篇核心論文共 101 頁均完整閱讀。採用的 66 張原幀、19 張實算圖及 7 張 TA 圖已逐張 native 檢視，Notebook 19 張同源 PNG 亦逐張檢視。另查看 Cho、Greff、Jozefowicz、NAS、Show Attend Tell 的關鍵論文原頁與官稿 beam 圖。

## 數值

使用獨立 NumPy 方程與中央差分重算，共 **585 checks、2,810,538 values**；最大絕對差 **2.434086265878932e-11**，失敗 0。六種 memory cell 的全資料分割、gate/c/h/logits、長 hold 曲線、三種 grammar 訓練後的 2,048 句取樣、attention forward/gradient、coverage、beam 候選、20 步 exact policy gradient、GRU reset 前後順序全部吻合。Notebook 補充的權重變化與新增 WRITE 7 亦核對完成；六種模型均從預測 1 改為 7。BLEU toy 的兩個 reference 均為 0.6，合併 precision 為 1，BP 均為 1。

## 已修正

1. 原片 5550 秒與 Show Attend Tell Fig. 5 的小提琴被模型稱為 skateboard；cell phone 出現在另一張照片。第 43 節與第 45 題已同步修正。
2. 第 4 節與第 4 題把 gradient clipping 改寫為「限制送進 optimizer 的梯度範數」，符合實驗採用 Adam 的更新方式。

正式稿、草稿、authoring blocks、exercises JSON 與 Markdown 題解已同步。最終正式稿與草稿一致，92 張圖片皆存在且唯一。Root 接續桌機／手機整合。

## 檔案

- 完整閱讀紀錄：sources/notes/20261114-eighteenth-gated-rnn2017-peer-reading-progress.json
- 主數值報告：sources/notes/20261114-eighteenth-gated-rnn2017-peer-numerics.json
- Notebook 補充數值：sources/notes/20261114-eighteenth-gated-rnn2017-peer-numerical-extras.json
- 結構化互審：sources/notes/20261114-eighteenth-gated-rnn2017-peer-review.json
