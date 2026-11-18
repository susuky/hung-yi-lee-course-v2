# Sparse Reward 2018 — 獨立互審

- Reviewer：/root/fifth_vocoder_resume
- 日期：2026-11-14
- 狀態：通過，可交 root 整合
- 作者草稿：sources/notes/20261114-seventh-sparse-reward2018-lesson.json
- 數值紀錄：sources/notes/20261114-seventh-sparse-reward2018-peer-numerics.json
- 獨立重算程式：.qa/20261114-seventh-sparse-peer-numerics.py

## 閱讀與圖像範圍

已完整閱讀 34 節正文、40 題及題解、632 行實驗程式，以及 Notebook 全部 28 格。Notebook 的 14 個程式格保留連續 execution_count 1–14，沒有 error output。

採用的 17 張原片關鍵幀、1 張官方投影片與 5 張實驗圖，全部以原尺寸開啟檢查。原幀時間為 120、500、620、930、1105、1170、1240、1280、1298、1320、1340、1510、1545、1580、1685、1740、1804 秒。圖的標題、軸、顏色、曲線與正文敘述已逐項核對；九格學習圖的平均曲線與首次全成功檢查點中位數，在正文有各自解釋。

所有正文本地連結均有檔案；23 張圖片的宣告尺寸與實際尺寸一致。表格均有 caption 與可鍵盤捲動容器，pre 均有 tabindex。使用專案內 KaTeX 解析全部 54 式，0 errors。

## 原始來源核對

- UNREAL，arXiv:1611.05397：§3.1–3.4、PDF 第 4–6 頁與 Appendix B（第 12 頁）。確認 pixel control 的共享路徑、平均 RGB 絕對變化、84×84 輸入中央 80×80 的 20×20 區域，以及 reward prediction 的零／非零各半。三類均勻分配沒有被誤當成原方法。
- Reverse Curriculum Generation，Florensa et al. 2017：§3–4、PDF 第 3–6 頁、Algorithm 1 與 Procedure 2。確認已知目標／reset、以環境動作產生附近狀態、保留舊起點、利用訓練軌跡估成功率，以及固定原始起點分布評估。
- Hierarchical Reinforcement Learning with Hindsight，arXiv:1805.08180v1：§3.2–3.6、PDF 第 3–6 頁、Algorithm 1–2。確認 2018 HierQ 的 0/1 reward、低層全目標更新、高層以實際抵達狀態作 action replay、五格案例的固定向右假設，以及兩層各自的動作時間尺度。
- Learning Multi-Level Hierarchies with Hindsight，arXiv:1712.00948v5：§4.1–4.5、PDF 第 4–7 頁與 Appendix Algorithm 1（第 12 頁）。確認 2019 HAC 的 −1/0 reward、到達目標的零 discount，以及無探索雜訊測試失敗時 −H、discount=0 的資料。
- Training Agent for First-Person Shooter Game with Actor-Critic Curriculum Learning：PDF 第 5 頁 Table 3。核對八級速度／生命值與 Class 0 使用 Pistol、其餘使用 RocketLauncher 的差別。

官方投影片中 UNREAL 的補充有明確來源標示。影片口述 HW4-3 的延伸練習，也保留「口述作業延伸」的來源範圍。

## 獨立數值結果

331 項數值與紀錄核對全部通過：

1. 以吸收 Markov chain 的 41×41 轉移矩陣取 80 次方，重算全部 24 個最終策略的 41 個狀態成功率；與作者的反向動態規劃一致。原始均勻起點與最遠起點數值也一致。
2. 從每個 run 重算所有平均、樣本標準差、最小／最大值；生成起點的步數有計入總成本，完成局數與各起點計數一致，空 SoID 的 4 個停止 run 有保留實際原因。
3. 重算九格 48 個 run 的首次全成功檢查點、各方法中位數與 scalar Q 更新量。flat 與 flat_all_goals 的同 seed 評估歷史及最終動作值逐項相同。
4. 用 Fraction 重算五格 Bellman 更新波、兩層第二局的三個關鍵更新，以及 2019 HAC 三筆 replay 的 target／更新值。
5. 只借 PyTorch 建立指定 seed 的初始權重與輸入，另寫 NumPy float64 的 encoder／所有 head forward、RGB 區域逐像素平均與解析反向梯度。三種 loss 的梯度路徑與數值一致。
6. 獨立做一次 SGD 更新 encoder 與 pixel head：Actor 頭參數變化為 0，logits 最大變化對上 0.010012611746788025；再重算更新後的三個 loss，對上 Notebook 第 0 步紀錄。

## 已修正並 fresh-read 驗收

- Notebook 與實驗開頭分別列出 results.json 與圖片的實際輸出目錄。
- 620 秒 alt 改為畫面實際呈現的「ICM 內在獎勵與環境獎勵相加後更新 Actor」。
- 1170 秒 alt 改為單張圖可見的「已套入桿子的板子／接近完成的位置」。
- 作者先前已將 ASR gap 的閱讀紀錄寫為「補轉並核讀」；紀錄描述實際做過的文字閱讀。

未修改作者草稿、正式講義、目錄或共用應用檔案。
