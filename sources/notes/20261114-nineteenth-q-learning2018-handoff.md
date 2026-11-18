# Q-learning 2018 作者交接

68 節、68 題、86 圖已完成。原片 60 張投影裁切保留完整原幀；22 張實算圖與 4 張助教原幀均已核讀。

## 數值與 Notebook

六組各 6,000 環境步，共 36,000；表格 18,000 更新，DQN 17,811 更新。六組最後都採六格繼續，精確起點價值 2.9520333565。Q 誤差仍有差異，正文將策略與估值分開展示。

Notebook 共 41 格、21 程式格、8 PNG，從零重跑全部六組。57 個陣列、7,578,807 個數值與主實驗最大差 0。146 維梯度差分最大誤差約 6.01e-10。

## 來源範圍

784 創作者字幕；125 段缺段 ASR 與 15 段 Slither 補查。RL v4 57 頁、IRL v3 39 頁及兩份原始簡報、30 非空白 notes。8 筆論文共 85 頁。HW15 短 TA 全片承接第18批已讀，4採用頁本輪再次逐張看。

## 需要在互審保留的差異

- 公開日 2018/01/18，錄影日期未列出；直接課表列是2019、2020。
- Qpi評估/改善和Qstar Bellman分開推；八局TD原圖符號在正文更正。
- Rainbow原文六擴充，正文加上DQN底座列七行。
- A3C原始實作為單台多核心CPU；dueling的v head按動作算術平均。
- GAIL圖畫D_expert，actor使用−log D_agent；更新時固定分類器。
- GCL影片20 demos、75%/0%；論文25–30 demos、Table1的84.7%/34%各自保留。
- HW15是PG/Actor-Critic；ZR2AZgupIpc留第20批獨立課。

## 檔案

主要路徑、來源全文、各NPZ欄位及所有圖均列在同名handoff.json與fullscope.json。正文為 sources/notes/20261114-nineteenth-q-learning2018-lesson.json；Notebook為 notebooks/20261115-q-learning2018.ipynb。186式KaTeX零錯誤、零warning；176本地連結無缺失。根代理負責正式整合與桌機／手機畫面。

## 獨立互審

已通過。完整紀錄：sources/notes/20261114-nineteenth-q-learning2018-peer-review.json；數值重算 148 組／7,595,013 值全過，四處圖說已同步修正。接續根代理正式整合與桌機／手機檢視。
