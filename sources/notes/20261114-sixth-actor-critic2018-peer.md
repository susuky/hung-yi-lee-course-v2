# Actor-Critic 2018：獨立互審

審查者：root  
日期：2026-11-14  
草稿：sources/notes/20261114-sixth-actor-critic2018.lesson.json

## 結論

通過。36 節、40 題、642 行實驗程式已全文閱讀。92 項獨立數值核對全部通過，最大絕對差為 1.6365789279326748e-10。另以新的模型實例載入保存的 actor 與 critic，重新走完固定 41 個起點、各 12 步的評估；平均折扣回報仍為 −0.01464588680608864，逐起點回報與 critic 預測均符合保存結果。

## 來源與推導

- 官方 AC.pdf 全部 18 頁文字，以及 AC.pptx 全部 18 張文字、備註與連結均已讀。
- A3C 原論文第 14 頁 Algorithm S3：核對 local snapshot、尾端 bootstrap、由後往前的 return、sum 累積以及對當前 global 參數套用梯度。
- DPG 原論文第 3–5 頁：核對 on-policy 定理、Jacobian 方向、off-policy 近似及 critic action 導數。正文自行定義 m×p 的 action Jacobian，轉置後乘 m×1 的 action gradient，尺寸一致。
- DDPG 原論文第 3、5 頁：核對 replay action、當前 actor action、兩份 target、MSE 與 Polyak 更新。
- GAN/AC 原論文第 4 頁：核對歷史表格三種顏色的語意，正文沒有把當時的整理改寫成現行通則。
- 逐張以原尺寸複查影片幀 635、1318、1605、1858、1976、1995 秒，以及官方 PDF 第 12 頁。八張實算圖全部原尺寸檢視，圖例、軸、數值與正文相符。
- 作者已完成全片 creator 字幕、短空檔重聽及 37 張候選幀的閱讀；本次互審另重點核對 TD 期望式、非同步更新、固定 critic 的反傳、四處 DDPG 改動與 GAN 表格。

## 獨立計算

可重跑程式：.qa/20261114-sixth-actorcritic-peer.py  
完整結果：sources/notes/20261114-sixth-actor-critic2018-peer-numerics.json

| 範圍 | 檢查內容 |
| --- | --- |
| 回報與 TD | 五種回報的平均、變異數、樣本平均變異數，兩種轉移的 target 與條件平均 |
| Entropy | reward 與 entropy 梯度、有限差分、更新後機率、最佳機率，以及 β 改為 0.05 的方向 |
| A3C | 三步 return、advantage、actor/value 梯度，以及三種中央參數更新與目標值 |
| DPG | action、action 導數、Jacobian、平均梯度、autograd、有限差分、更新後 Q |
| Critic 曲線 | 微小值擾動造成的斜率差與方向反轉 |
| DDPG 手算 | 兩筆 target、四係數解析/有限差分梯度、critic 更新、actor 更新、兩份 target 更新 |
| 共享係數 | 第一筆誤差微升與整批 loss 下降同時成立 |
| 連續控制 | 參考控制器 Riccati 遞迴、零動作回報、真實互動/更新次數、14 個 checkpoint 平均 |
| 保存模型 | 重新載入最後權重，獨立跑完 41×12 步，核對每個回報、預測、RMSE 與平均偏差 |

互審沒有匯入或重跑作者的訓練程式。數值以獨立 NumPy/純量運算、有限差分及保存權重的實際推論取得。

## 程式與教材

18 個 Notebook 程式格均有連續 execution_count，0 error，八張圖已嵌入；執行紀錄與 6,500 次互動、6,100 次 actor/critic 更新相符。原始程式的 target 分支使用 no_grad；actor step 凍結 critic 參數並保留 action 的導數；有限局長包含在觀察中，真正終止時遮罩 future 項。

30 張圖片的實際尺寸、alt 與所有本地檔案引用均有效。40 題的答案與本文數值逐項核對。將 ddpg-change-three 的「第一行／第二行」改為直接指名 critic loss／actor loss，避免公式分行後的位置描述失準。

後續由 root 進行正式整合及桌機、手機畫面檢查。
