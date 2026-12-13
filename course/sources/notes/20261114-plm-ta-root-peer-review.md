# 2026-11-14 TA 講義獨立內容審查

審查者：root；稿件：sources/additions/20261114-plm-efficient-adaptation-ta-2022.json。

完整讀取 38 節、45 題（含選項、答案、詳解），並逐項比對 experiments/20261114_plm_efficiency_results.json。涵蓋 verbalizer 類別順序、PET logits/temperature 順序、LM-BFF 每類標記預算、T0、ALBERT、Adapter、LoRA、Prefix、Soft Prompt、權重保存帳本及 BERxiT。

## 已核對的核心推導

- 三類分類 head：3×768＋3＝2,307。
- Adapter 每模組 2dr＋r＋d＝25,360；24 個模組為608,640；LayerNorm是否更新的論文設定與本文統一帳本分開交代。
- LoRA 低秩形狀、7參數玩具例、alpha/r合併、A隨機B零時第一步梯度均正確；FFN示意與原論文attention選位已交代。
- Prefix共用softmax分母，原輸出5變7.5，delta為2.5；2Lnd部署參數與重新參數化MLP的訓練時點已分開。
- 100任務帳本採十進位MB與float32，逐項數字吻合。
- 早退95%保留率乘70.1得到66.595；33%層數節省對應16.08平均層。表格使用confidence，前段LTE為獨立方法，已明列。
- 六筆軌跡各門檻退出層、答對筆數、平均成本一致；真實模型逐層停止與active batch索引有具體說明。

## 編輯回饋

summary刪除製作數量，改寫為學習目標；作者確認PyTorch官方文件的固定版本網址。此兩項由作者更新。作者已逐張實看51張採用原幀；本次root審查以全文、公式與執行結果為主。正式站點影像與公式呈現另由root於整合後驗收。

結論：內容通過；production待正式合併與UI驗收後更新complete。
