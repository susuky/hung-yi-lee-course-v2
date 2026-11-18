# Actor-Critic 講義：root 內容複核

- 日期：2026-11-10 UTC
- 草稿：`.qa/math-actor-critic-draft.json`
- 草稿 SHA-256：`4e1dffce5ede86a5d9153cfaaaea27b15dd65161ebf5a03d2cadbb93b7eaf91e`
- 結論：28 節正文、16 題與解答逐一讀完，內容通過。正式化可僅將 status 改為 ready；來源合併與瀏覽器檢查另行記錄。

## 原片、圖文與原始文獻

作者完成 Cf-WkM-Xef0 的 836 段字幕、64 頁投影片、24 張候選原幀與採用 15 幀的逐張查看。root 親自查看六張原尺寸畫面：frame-000601、frame-000684、frame-000940、frame-001510、frame-001574、frame-001628.webp。核對 TD 兩端的相同網路、八局資料、MC 與 TD 的不同答案、TD advantage、共享網路及 Rainbow 比較圖，圖說與原畫面相符。

root 親自查看三張實算圖：eight-episode-values.png、learned-actor-and-critic.png、mc-td-actor-variance.png；與結果檔的數字、座標及圖說相符。

原始文獻複核：A3C 1602.01783v2 第 4 頁的 n-step advantage、共享非輸出層、entropy，以及第 14 頁 Algorithm S3 的反向累積、terminal bootstrap 與非同步更新；Rainbow 1710.02298v1 前兩頁的六項 DQN 擴充、57 遊戲圖表與 target network；Gymnasium Handling Time Limits 的 termination/truncation 機制。講義以同步小模型教梯度，A3C 的非同步實作另行交代。

## 程式與結果

完整讀過 `experiments/math_actor_critic_examples.py` 的 382 行，SHA-256 `0dc2c00dfdfc7d6094fc26e69f76c2a7f6899242859daa6f32e835c24f63ce5f`。完整讀過 `experiments/output/actor-critic/results.json` 的 1,784 行，SHA-256 `80bbf4557313f69ea546ef95a2e06bb37146d1a0ba97e46adc3ba1ced2953796`，涵蓋 19 組、49 checks 與 16 個訓練紀錄點。

- 固定策略兩步遊戲：V=(1.8,3)，兩狀態 advantage 為 (−.8,1.2)／(−3,2)。Bellman 聯立解為 (490/31,530/31)，與 500 次迭代一致。
- 八局九次訪問：MC=(0,.75)；同步批次 TD 的頭三步為 (0,.6)、(.06,.72)、(.126,.744)，反覆更新趨近 (.75,.75)。時間順序只跑一遍且 α=.5 得到 (0,.4921875)。正文保留資料、更新順序與狀態是否包含歷史的條件。
- Semi-gradient：固定 target 的梯度 −1.8，兩端同時微分得到 +1.44；正文清楚指定 stop-gradient 的位置，並解釋同一參數可同時出現在左右兩端。
- 相同 actor 期望梯度 .48；MC 與 TD 的變異數分別 .9024／.0384。Critic 下一狀態估錯 −3 時，actor 期望方向改為 −.24；目前狀態 baseline 加 7 保持期望不變。
- n-step targets 5.5、7.66、10.333；terminal 三步為 5.23。TD telescoping 為 6.333。真正結束 target=1，外部截斷 bootstrap target=4.6；reset 後的新狀態不可接到舊 transition。
- 共享 trunk 的 actor/critic 梯度相加，head 的相依關係與固定數值 advantage 的有限差分檢查一致。shape (3,) 與 (3,1) 的廣播錯誤及正確逐樣本 loss 都有具體算例。
- 兩局三筆 transition 的一次更新以 episode 為平均分母，得到 p=.4125424、q=.6095605、V=(1.82,3.1)。
- 實際 A2C 訓練 seed=731，600×64=38,400 局、74,457 transitions；γ=1，actor lr=.08、critic lr=.1，最後 p=.99450557045、q=.9951448471，真實期望回報 4.95387989888，critic=(4.9585398296,4.9633349054)。16 個 checkpoint 已逐項讀取。正文表達的是這個小型環境中的訓練結果。
- 五步鏈的獎勵傳遞、策略期望 Q=2.6 與 max Q=5 的差異，與公式及實算一致。

## 渲染與片段

已讀作者渲染記錄 `sources/notes/author-math-actor-critic-render-check.json`：226 個 KaTeX 表達式、60 個本機引用、28 節、16 題、18 張圖、4 個可執行 Python 片段均通過。四個片段原文、stdout 與 assertions 已逐一讀完。root 未重跑已完成的數值訓練；以程式、完整結果及獨立推導核對。

沒有未解決的內容修正。正式檔、catalog／字幕索引、兩條學習路線與桌面／手機顯示的結果會加入本輪整合紀錄。
