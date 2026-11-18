# Reinforcement Learning 2016：作者交接

狀態：peer-ready。草稿在 sources/notes/20261114-eighteenth-reinforcement-learning2016-lesson.json，正式網站由 root 整合。

## 成品
- 63 節、63 題、57 圖：37 張主片原幀、5 張 HW15 TA 原幀、2 張官稿原頁、13 張實算圖。
- Notebook：notebooks/20261114-reinforcement-learning2016.ipynb，53 格、27 程式格已執行，7 張內嵌 PNG 逐張看完。
- 題解：notes/reinforcement-learning-2016-exercises.md。
- 40 個公式已用專案 KaTeX 渲染通過；本地連結、圖片、替代文字、尺寸與捲動區域均完成作者檢查。
- 完整數據：experiments/output/reinforcement-learning-2016/。

## 閱讀
- W8XF3ME8G2I 3981.574 秒，849 段創作者字幕全文。
- 2016 v6 PDF 53 頁、2017 v4 PDF 57 頁、PPTX 57 張與 20 則非空白備註全文。
- Policy Gradient 1999 7 頁、Interactive Spoken Content Retrieval 5 頁、Dialogue Generation v3 11 頁、A3C 10 頁，共 33 頁全文。
- HW15 NHvSxdrDtfw 418.993 秒，本機 medium ASR 14 段全文；5 張原幀核對任務、兩套更新、結果圖、report.pdf 要求。
- 詳細候選／採用原幀、原頁核讀範圍見 reading-progress.json。

## 數值互審入口
訓練程式 experiments/reinforcement_learning2016.py；繪圖程式同名 _figures.py；Q 精確改善程式同名 _policy_iteration.py。
三個 seeds 20261114/15/16，六路線，每條 320 updates、每批 64 episodes。Actor 50 參數、Adam lr .025；critic 三個獨立狀態值、Adam lr .05；CPU float64。
全套共 368640 episodes、843890 transitions、5760 actor updates、960 critic updates。

NPZ 保存每一步參數、policy、critic、actions、mask、rewards、return_to_go、weights、loss gradient、loss、sample return、exact J/V；每個 seed 的 uniform tape 也保存。Final JSON 提供具名參數、hidden、logits、policy、V、Q、五路徑機率。NumPy 可直接重算 forward、梯度及 Adam 更新。

主實驗 γ=1。Full/RTG/exact baseline/learned baseline 最後 J≈3.4998，immediate/greedy≈0.9999。初始精確梯度 50 座標與中央差分最大差 1.42953e−10。
Notebook 全套重跑 18 runs，最後 J 與原結果最大差 0；後來只重執行修正 heatmap 與新 Q 小算例，沒有再跑主訓練。

## 來源與教學細節
- 2016 課表原列 2016/01/06，影片上傳 2017/01/14；正文保留兩欄用途。
- 2016 p43 原圖價值差次序反；2017 p45 已改正；採 target=r+γVnext，delta=target−V。
- RTG 的初始總梯度變異 12.46818 比 full 11.58539 高；精確 V 是 8.49478。保留實測並說明跨時間共變異。
- 同批平均 baseline 的 (N−1)/N 結果只用 iid 單步 bandit；learned baseline 權重用 batch 更新前估值。
- 若目標定義為起點折扣 J0，score estimator 保留外層 γ^t；主實驗 γ=1，TA 的 Gt 寫法另按來源描述。
- Qπ 代表選一次 a 後繼續目前 π。精確 greedy policy improvement 兩輪：入口 V .834026→1→3.5。原片範圍與2017官稿延伸分別標示。
- 原片結尾 critic/A3C/maze/racing/總結均涵蓋；A3C 賽車 reward 是沿賽道中心方向速度。
- HW15 舊 Colab download 404、Slides PDF export 410，TA影片完整可讀；沒有混入2021/2022的同號不同題作業。
- 主實驗是三步小環境；Lunar Lander 任務以 TA 來源說明。

## 下一步
Root 完整來源與數值互審，再做正式整合及桌面／手機 UI。本作者接續 Gated RNN 的完整互審。未 commit/push，未改共享 app/catalog。
