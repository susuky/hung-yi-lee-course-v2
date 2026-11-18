# HW13 2022 交叉審閱（2026-11-13）

審閱者：ml2022_assignments。講義：content/lessons/network-compression-workshop-2022.json。

## 審閱範圍

已完整閱讀 35 節正文與 26 題練習、experiments/ml2022_hw13_local.py 全部 253 行、follow_along Notebook 全 19 cells（含 9 格程式與已存文字輸出）、官方 HW13 PDF 全 23 頁、官方 pruning Notebook 全 4 格。官方主 Notebook 已讀模型、資料集、KD、訓練、驗證、推論與輸出對應 cells，另逐行讀 cell 27 的 10 epochs 已存輸出及 cell 29 的 evaluation 檔名輸出。讀取 results.json、notebook-variant.json、作者 reading 與 data-acquisition 紀錄；220 個選樣檔名與標籤及各輪預測以程式重新計數。

已在原尺寸觀看 pruning-curve.png、official-training.png、原片 frame-001445.webp。原片畫面上的 KL(p||q) 與學生／教師符號對照確有方向歧義；講義採 PyTorch 實際定義 KL(teacher||student)，方向正確。第一次訓練圖的 view_image 舊 request 回傳先前快照，重新以新 request 讀取現檔後，第一點 32.708%、第二點 38.324% 與 cell 27 一致。

## 獨立核對結果

- Dense / same-width DW-PW / wide DW-PW：87,907 / 13,411 / 86,731 參數，MAC 859,378,124 / 152,193,484 / 438,243,712。以各層空間尺寸、卷積核與 bias/BN 數目另行算術計算，完全吻合。
- Notebook 的末層 384-channel 變體：68,555 參數與 393,939,968 MAC，獨立算術一致。
- 官方資料數 9,866 / 3,430 / 3,347；選樣為 validation 每類 20 張共 220，11 類標籤均與檔名前綴一致。
- 剪枝 0 / .2 / .4 / .6 / .8 / 1，正確張數重新由全部預測與標籤計為 190 / 191 / 180 / 31 / 20 / 20。Conv2d 權重被遮罩數以每層 round(amount * numel) 重算為 0 / 2,233,383 / 4,466,765 / 6,700,147 / 8,933,529 / 11,166,912。
- .8 全預測 class 0，1.0 全預測 class 8，各命中該類 20 張；相同 accuracy 對應不同 CE 的解讀成立。
- 原模型、80% mask、remove 後都保留 11,182,155 參數與 1,813,566,976 Conv/Linear MAC。mask 增加 44,667,648 bytes；remove 清除額外 mask、保留權重形狀，實際輸出差 0。
- 12 次 CPU 單張推論量測的中位數另計為 28.37855 / 35.29260 / 29.23450 ms，與講義吻合。
- KD 例子的 CE、forward/reverse KL、T=4 的 T² 補償與混合 loss 均與實驗輸出吻合；教師 eval/frozen/no_grad 與 optimizer 只含學生的程式可讀性足夠。
- 原始檔案路徑 split("/") 在 Windows 的標籤問題、Path.stem 修正，以及 batch=1 時 squeeze 移掉批次維度、tolist 保留清單的說明與程式相符。
- 官方儲存訓練輸出最佳 validation 為 epoch 9、0.50845，末輪 0.50583，圖與正文皆對上。

## 提交作者的小修

teacher-mode 一句「學生每一輪仍要進入 train()，參數才會照訓練路徑更新」容易把模式切換讀成參數更新的開關。已建議改為「學生每輪用 train()，讓 BatchNorm/Dropout 採訓練行為；參數更新由梯度與 optimizer.step() 負責。」

數值、資料切分、剪枝解釋與實作未發現實質錯誤。UI 最終閱讀由 root 接續。
