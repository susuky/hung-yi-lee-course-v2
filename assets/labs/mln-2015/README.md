# Markov Logic Network：從八個世界算到學習

打開根目錄的 **lesson.html** 就能閱讀完整圖文講義、42 題選擇題和 8 個詳解練習。公式與圖片都放在包內，離線可讀。每節附上原課／原論文來源，28 張原片畫面保留動畫中間步驟與片尾角色資料庫。

## 執行 Notebook

使用 Python 3.10 或更新版本。在解壓後的根目錄開啟終端機：

~~~powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m jupyter lab notebooks/20261121-mln2015.ipynb
~~~

由第一格往下執行。Notebook 有 62 格，其中 31 格程式會產生實際輸出；內嵌 11 張圖方便直接閱讀。執行結果保存在 **notebook-live/mln-2015/**。

課堂權重是 (1.5, 1.1)，每個完整世界依序寫成 **F_AB、H_A、H_B、R_A、R_B**。固定朋友關係與 A 很宅後，剩餘未知值的順序是 **R_A、H_B、R_B**。Notebook 每張表都標明目前使用的順序。

## 可以動手改的地方

| 改哪一格 | 觀察什麼 |
| --- | --- |
| WEIGHTS | 八世界的機率、三個邊際、Gibbs 更新與圖上的精確參考線 |
| SAMPLING_SEED、BURN_SWEEPS、KEPT_SWEEPS | 三條鏈的累積頻率 |
| WORLD_COUNTS | 單人四種世界的擬合權重；例如 (9,2,5,4) 的成立率為 0.9，最優權重變成 log 3 |
| DATA_WEIGHTS、SAMPLES、TRAIN_SIZE、L2 | 實訓的資料、第一步、完整 history 與保留資料 NLL |

每次改完，從該格往下執行。作圖函式讀本次算出的結果，標題、機率和曲線會一起改。

Notebook 結尾已有第二組實驗：把朋友權重設成 0。此時 B 自己仍有研究規則，P(R_B=1) 約為 0.620515。

## 從命令列跑

在包的根目錄：

~~~powershell
python assets/labs/mln-2015/mln_lab.py --output-dir mln-output
python assets/labs/mln-2015/mln_lab.py --w2 0 --output-dir mln-friend-zero
~~~

這兩個指令會各自保存固定算例、完整訓練、Gibbs 抽樣與 9 張圖。第一個預設結果與講義相同；第二個把朋友權重改成 0。

## 包內的實驗

- 真值表、三人 grounding 數量與硬規則候選。
- 單人四世界、兩人八世界、joint MAP 與邊際機率。
- 一輪 Gibbs 的每步條件機率、8×8 random-scan kernel，以及三條實際抽樣鏈。
- 完整資料、條件式資料與缺值資料的 likelihood、梯度和 Hessian。
- 缺值公式的後驗正規化與原投影片式子的數值對照。
- Pseudo-likelihood、負權重、CNF 子句的權重對應。
- 512 筆生成資料中的 384 筆訓練、128 筆評估，400 次精確權重更新。
- 官方 UW-CSE 五份資料與 94 條公式的逐檔讀取。
- Alchemy 輸入例及對應指令，見 **assets/labs/mln-2015/alchemy/README.md**。

## 主要檔案

| 路徑 | 內容 |
| --- | --- |
| notebooks/20261121-mln2015.ipynb | 完整可執行 Notebook |
| assets/labs/mln-2015/mln_lab.py | 本課計算、抽樣、實訓與作圖 |
| assets/labs/mln-2015/results.json | 預設精確算例、中間值與官方檔案統計 |
| assets/labs/mln-2015/training-results.json | 全 512 筆資料、切分、第一步、401 個訓練狀態 |
| assets/labs/mln-2015/gibbs-samples.npz | 抽樣亂數與保留 bits |
| sources/data/mln2015/alchemy/uw-cse/ | 官方五份 .db 與 README |
| sources/code/mln2015-uw.mln | 官方 predicate 宣告與公式 |
| sources/pdf/mlds2015-mln-v3.pdf | 原課 24 頁 PDF |
| sources/notes/ | 原始素材閱讀範圍、章節對照與獨立數值覆核 |

## 來源

原課是 MLDS 2015/11/27 Markov Logic Network，錄影長 40:52.992。

- [原片播放器](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/Lecture/MLN%20(v3).ecm.mp4/index.html)
- [官方投影片](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/Lecture/MLN%20(v3).pdf)
- [Richardson & Domingos 2006](https://alchemy.cs.washington.edu/papers/richardson06/richardson06.pdf)
- [Domingos & Lowd 2009](https://ics.uci.edu/~dechter/courses/ics-275b/spring-13/markov-logic-book.pdf)
- [Alchemy](https://alchemy.cs.washington.edu/)
- [UW-CSE 官方資料](https://alchemy.cs.washington.edu/data/uw-cse/)

講義將課堂報告的 UW-CSE 統計、2006 論文統計與本次五份檔案的實讀數字分列。原課 p22 與指定書印刷 p57 的缺值梯度，已按 log likelihood 微分寫出後驗 P(h|x)，並用可執行算例逐項對照。
