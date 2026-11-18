# 2020 進階 RL 助教講義：作者交接

正式稿：content/lessons/reinforcement-learning-advanced-ta-2020.json
草稿與八個 part 已同步。80 節、80 題、83 張圖（主片 60、HW15 3、實算 20），169 組公式。
來源：全片 6,124.474 秒，207 段本機 ASR 全讀；204 候選幀、23 接觸表、78 張主片原幀 native；21 篇 475 頁全文、48 張原論文頁 native。另讀 HW15 全片 14 ASR，重看採用的三幀。

## 已執行實驗

- 6 個 65 參數 dynamics MLP，各 1,600 Adam updates；wide/narrow 覆蓋範圍，三個 seeds。
- 24 組 MPC／oracle／random 控制評估，每組 48 局 × 24 步，192 候選計畫。
- 6 個 GRU meta-RL，各 1,000 updates × 128 trials × 12 pulls；保存完整測試動作、reward、policy、hidden。
- 9 個 RPS league，各 2,000 次雙方更新；保存所有 policy、對手分布、梯度與 current/time-average NashConv。
- Notebook 49 格／25 code，完整真執行 122.91 秒，20 張 PNG 全部 native。原執行 counts 1–25 保存在 notebook-run 的 full_run_execution_counts。

## 已納入 peer 找到的 Bayes 修正

Bayes 參考原用浮點 logodds 累加，精確平手可能留下微小殘值。改用整數 evidence_count。
以原 p0／ua／ur 重算六份 evaluation NPZ、run JSON、metarl-results；GRU 權重數值差均為 0。
三個 seed 的 Bayes 總分：8.783203125／8.78564453125／8.78466796875。
Notebook 只重執行匯入格與圖 9（cell indices 1、23），沒有重訓；圖 9 新輸出已再 native 檢視。execution_count 非連續來自這次正常局部重執行，完整執行歷史另存。
原 notebook-metarl-log 保留第一次訓練記錄，其中舊 Bayes 參考由 bayes-refresh.json 取代。

## 核對重點

保留 narrow H8、半途換規則、uniform archive 的負結果。三個 seed 和 current/time-average 指標分開。
DeepMimic／NPMP 分清；影片的 quadrant hide-and-seek 不能鎖斜坡，與主實驗六階段分開。
Social influence 的 marginal 使用自身動作 prior 加權；AlphaStar 百分比為排名。
沒有採用 MADDPG 附錄 Proposition1 的不一致推導；AlphaStar 圖說／門檻疑點記在 reading.json，正文用可靠軸標和角色職責。

## 下一步

父代理負責完整 peer 與 UI／整合；source peer 已分成 185＋142＋148 頁。
production claim 維持 in_progress／reviewed:false。
沒有改 shared app、catalog、README，也沒有重訓來處理 Bayes 修正。
