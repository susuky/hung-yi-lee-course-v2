# A3 的原始來源與實作對照

本包對應 ADL × MLDS 2017 Fall 的 Assignment 3：Game Playing。

| 材料 | 原始來源 | 本包用途 |
| --- | --- | --- |
| 原課頁 | https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A3.html | 題目、配分與提交規格 |
| 作業錄影 | https://www.youtube.com/watch?v=cenP7UIKyMw | 完整 21:45 作業解說 |
| 20 頁投影片 | https://docs.google.com/presentation/d/1Zir85WZ8WfoNt3Zmxv5AqOjNK5QEMqf9k05HYFp7S2k/edit | REINFORCE、DQN、bonus、報告與評分 |
| 原 starter | https://github.com/ADLxMLDS/ADLxMLDS2017/tree/master/hw3 | original/ 的10個檔案 |
| Berkeley Policy Gradients | https://rail.eecs.berkeley.edu/deeprlcourse-fa17/f17docs/lecture_4_policy_gradient.pdf | 軌跡梯度、reward-to-go、baseline、importance sampling |
| Berkeley Advanced Policy Gradient | https://rail.eecs.berkeley.edu/deeprlcourse-fa17/f17docs/lecture_13_advanced_pg.pdf | Natural gradient、TRPO、PPO與折扣目標 |
| Rainbow | https://arxiv.org/abs/1710.02298 | 六項 DQN 改進及組合 |
| GAE | https://arxiv.org/abs/1506.02438 | advantage 遞迴 |
| A3C | https://arxiv.org/abs/1602.01783 | 非同步 actor-critic |
| A2C／ACKTR 原始發表 | https://openai.com/index/openai-baselines-acktr-a2c/ | 同步資料收集與曲率近似 |
| ALE Pong | https://ale.farama.org/environments/pong/ | 原 Pong-v0 參數、動作與回饋 |
| ALE Breakout | https://ale.farama.org/environments/breakout/ | NoFrameskip-v4 與動作 |

## 來源版本

原課頁、錄影 08:30 的門檻為 Pong 30 局平均 >7、Breakout 100 episodes 平均 >50。
現存公開 PDF 第 10–11 頁為 >1、>40；課頁明定規格衝突時依嵌入投影片。
錄影 09:00 的下一頁把 DQN 也印成 >7，口述與前頁是 50。
本包兩份 Notebook 都把課頁／錄影與現存 PDF 的比較保留。

現存 PDF 明列中文報告最多 6 頁，以及每個模型各 10 分鐘完成測試、下載另計。
當年的截止時間為 2017/12/16 23:59（GMT+8）。

## 程式路徑

original/ 保留官方程式。dqn.py 的舊介面轉接直接載入原 wrapper 與原 test()；
envs.py、environment.py 為新主例接回 Gymnasium／ALE，main.py、test.py 保持原始入口。

兩套模型的詳細來源與差異在 README.md、README-fresh.md、provenance.json。
保存的128局／20,000步模型沿用已完成訓練，本次新增60局／16,000步主例與三組探索速度比較，
且以原 test.py 或原 test() 再完成對應評估。實際曲線與逐段資料在 outputs/。
