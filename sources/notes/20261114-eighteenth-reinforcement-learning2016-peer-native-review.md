# Reinforcement Learning 2016：後半圖片獨立互審

已逐張以原始尺寸開啟 **43 張採用圖（0-based indices 14–56）與 7 張 Notebook 輸出圖，共 50 張**。所有計算圖的數字與獨立 NumPy 重算吻合；6 處 alt 已依實圖修正。主代理負責的 indices 0–13 保留原分工。

## 已同步的修改

- **Index 22**：實圖左右兩欄顯示機率與回報，個別乘積沒有另畫成圖。
  新 alt：五種終止路徑的發生機率與整局回報；上方寫出加權平均 J 為 0.834026。
- **Index 28**：此時間點只顯示正回報分支，負回報分支尚未展開。
  新 alt：投影片顯示正回報的單筆更新：調整 θ，提高該狀態下已採取動作的機率。
- **Index 33**：此幀展示全部正回報的理想更新，尚未使用負權重。
  新 alt：投影片指出整局回報可能總是正值；a、b、c 三個動作旁都有向上箭頭，右側畫出重新分配後的機率。
- **Index 34**：描述此幀直接可見的 ideal 與 sampling 對照；softmax 影響由圖說和正文解釋。
  新 alt：上排比較三個動作都收到更新的理想情況；下排抽樣例子標出 a 沒被抽到，b、c 旁有向上箭頭。
- **Index 52**：圖中直接列出程式碼、報告格式與檔名，沒有圖表放進PDF的提醒。
  新 alt：HW15 繳交項目列出 Python 程式碼與報告，報告須為 PDF 格式並命名為 report.pdf。
- **Index 53**：此幀是整學期方法地圖，沒有模型函數、評分、選最佳函數的三步流程。
  新 alt：Learning Map 並列監督、半監督、非監督、遷移與強化學習，並在監督學習區標出線性模型、深度學習、分類與結構化學習。

修改同步到講義草稿、selected-assets，以及 sections/assets part2、part4。正式 lesson 檔在修改當下尚未建立。以當下磁碟內容讀入後定點替換，保留主代理對 120／240／270 秒、HW15 段落與 Q59 的修改。

## 43 張採用圖的讀取紀錄

每張皆由 WebCodex Windows 的 view_image 以 native MCP image content 開啟，再對照圖說、正文與數值。沒有使用縮圖索引代替單張閱讀。

| Index | 原圖與尺寸 | 讀取與核對結果 |
|---|---|---|
| 14 | `assets/frames/W8XF3ME8G2I/frame-001380.webp`（960×720） | 延遲 reward 投影片；Space Invaders 先移動後開火例子和圖說吻合。 |
| 15 | `assets/frames/W8XF3ME8G2I/frame-001440.webp`（960×720） | 可見 reward delay、圍棋犧牲眼前報酬與 actions affect subsequent data 三項，alt 和圖說吻合。 |
| 16 | `assets/frames/W8XF3ME8G2I/frame-001680.webp`（960×720） | Policy/value 交集 actor+critic，A3C citation 和 AlphaGo model-based 文字清楚可讀。 |
| 17 | `assets/frames/W8XF3ME8G2I/frame-001800.webp`（960×720） | Observation、action、reward 迴圈均存在；圖說以 θ 說明 actor 參數，正文提供定義。 |
| 18 | `assets/frames/W8XF3ME8G2I/frame-002040.webp`（960×720） | 實圖 left/right/fire 分別 0.7/0.2/0.1，softmax 分布講解正確。 |
| 19 | `assets/frames/W8XF3ME8G2I/frame-002340.webp`（960×720） | 圖示 actor 與 game 兩項 randomness，單局 R 和期望回報區分清楚。 |
| 20 | `assets/frames/W8XF3ME8G2I/frame-002460.webp`（960×720） | Trajectory 狀態、動作、reward 序列與 P(τ|θ) 可讀；正文開箱路徑機率相符。 |
| 21 | `assets/frames/W8XF3ME8G2I/frame-002580.webp`（960×720） | 期望的全路徑加權和與 N 次策略抽樣平均並列，式子與正文一致。 |
| 22 | `assets/experiments/reinforcement-learning-2016/02-five-paths.webp`（1662×663） | 五路徑機率 57.59/24.31/10.49/5.71/1.90%，回報 1/−.25/.5/5.5/−2.5；J=.834026。圖中未分別繪出貢獻，將 alt 改為描述兩欄與總 J。 |
| 23 | `assets/frames/W8XF3ME8G2I/frame-002700.webp`（960×720） | Gradient ascent 參數加上正梯度；講義下降 optimizer 的負 loss 符號正確。 |
| 24 | `assets/frames/W8XF3ME8G2I/frame-002820.webp`（960×720） | 圖中導數作用在 P(τ|θ)，R black-box 註解清楚；正文 θ 不直接改環境的條件完整。 |
| 25 | `assets/frames/W8XF3ME8G2I/frame-002940.webp`（960×720） | ∇p=p∇log p 的乘除與原機率框選可讀，推導無誤。 |
| 26 | `assets/frames/W8XF3ME8G2I/frame-003000.webp`（960×720） | p(s1) 與 action/environment 因子相乘，正文取 log 後消掉 θ 無關因子正確。 |
| 27 | `assets/frames/W8XF3ME8G2I/frame-003120.webp`（960×720） | 1/N 局數平均、Tn 步數加總一致，沒有誤換成總步數平均。 |
| 28 | `assets/frames/W8XF3ME8G2I/frame-003240.webp`（960×720） | 3240 秒畫面目前只展開 R>0→提高該動作機率；負回報尚未出現，alt 將改為實際正回報箭頭。 |
| 29 | `assets/frames/W8XF3ME8G2I/frame-003300.webp`（960×720） | 完整正負回報更新分支，以及 cumulative reward 對比 immediate reward 橘底說明均可見。 |
| 30 | `assets/experiments/reinforcement-learning-2016/03-credit-assignment.webp`（1433×677） | 3×3 權重圖為 R=[5.5,5.5,5.5]、G=[5.5,5.75,6]、r=[−.25,−.25,6]，文字與獨立重算一致。 |
| 31 | `assets/frames/W8XF3ME8G2I/frame-003480.webp`（960×720） | τ13 action a 得2；τ15/17/33 action b 各得1，四筆例子吻合。 |
| 32 | `assets/experiments/reinforcement-learning-2016/04-log-probability.webp`（1433×650） | 左右 logit 軸及正負梯度均正確：log 為 ±.1875，直接 p 為 ∓.046875。 |
| 33 | `assets/frames/W8XF3ME8G2I/frame-003600.webp`（960×720） | 3600 秒為所有 R 皆正的 ideal case：a/b/c 三支向上箭頭及重新分配後機率。alt 將移除尚未出現的負回報敘述。 |
| 34 | `assets/frames/W8XF3ME8G2I/frame-003660.webp`（960×720） | 3660 秒出現 sampling 與 a not sampled；b/c 向上箭頭。alt 將直接描述這個視覺差別。 |
| 35 | `assets/frames/W8XF3ME8G2I/frame-003690.webp`（960×720） | 3690 秒公式出現 R−b，並有未抽到動作機率下降的黃色說明。 |
| 36 | `assets/experiments/reinforcement-learning-2016/05-baseline-one-update.webp`（1568×663） | 初始機率 .2/.3/.5；抽 B 以原 reward 更新 .194/.349/.457，扣2.7更新 .205/.227/.568，與重算值吻合。 |
| 37 | `assets/experiments/reinforcement-learning-2016/06-baseline-variance.webp`（1419×663） | baseline 0/2.7/2.235484 的 trace3.3558/.3912/.257419 及 b10 的37.6358 均吻合重算，均梯度一致。 |
| 38 | `assets/experiments/reinforcement-learning-2016/11-same-batch-baseline.webp`（1419×663） | C logit 梯度 .65，same-batch N1…5為0/.325/.4333/.4875/.52；LOO從N2起維持.65，圖沒有畫出未定義N1 LOO。 |
| 39 | `assets/experiments/reinforcement-learning-2016/07-learning-curves.webp`（1838×766） | 六組3seeds曲線顯示中位數與min/max、前55與全320更新；四組走向3.5，兩組停1，坐標與legend吻合。 |
| 40 | `assets/experiments/reinforcement-learning-2016/08-final-policy.webp`（1460×771） | 6×3熱圖各格三seeds中位數；前三列action語意標明。眼前組 .005/.022/.824%，argmax組 .008/.204/.148%，與final資料吻合。 |
| 41 | `assets/frames/W8XF3ME8G2I/frame-003750.webp`（960×720） | Vπ(s) 定義、actor dependence 與 scalar 輸出圖俱在，正文解釋目前策略正確。 |
| 42 | `assets/experiments/reinforcement-learning-2016/09-critic-tracking.webp`（1838×609） | 三位置 actor 真值與 critic 橘線、seed20261114、0–320更新座標完整，終值3.5/3.75/4和數值驗算吻合。 |
| 43 | `assets/frames/W8XF3ME8G2I/frame-003820.webp`（960×720） | A3C 迷宮第一人稱走廊及前方綠色物體可見，時間點與示範敘述吻合。 |
| 44 | `assets/frames/W8XF3ME8G2I/frame-003840.webp`（960×720） | A3C 賽車原幀有道路、儀表、路旁設施與課堂標題；圖說與 TORCS 文本相符。 |
| 45 | `assets/experiments/reinforcement-learning-2016/10-gradient-variance-and-bias.webp`（1689×677） | 50參數單局 variance11.5854/12.4682/8.4948/1.8013；三組零bias、即時組.444428，圖與獨立重算一致，保留RTG變異較高的結果。 |
| 46 | `assets/experiments/reinforcement-learning-2016/12-discount-objective.webp`（1433×677） | 折扣曲線 −.25−.25γ+4γ² 與1交點γ=.5911，端點−.25/3.5與圖說一致。 |
| 47 | `assets/experiments/reinforcement-learning-2016/13-reward-shift.webp`（1406×677） | 一步小獎1→−1，三步大箱3.5→−2.5，柱高、正負和扣分次數皆正確。 |
| 48 | `assets/frames/NHvSxdrDtfw/frame-000045.webp`（1280×720） | HW15 00:45原幀明列 Policy Gradient、Actor-Critic、OpenAI gym Lunar Lander，跨年作業歸屬文字清楚。 |
| 49 | `assets/frames/NHvSxdrDtfw/frame-000150.webp`（1280×720） | HW15 REINFORCE 偽碼整局抽樣後逐步Rt折扣加權，caption Gt採本文記號，後文說明γt係數來源。 |
| 50 | `assets/frames/NHvSxdrDtfw/frame-000255.webp`（1280×720） | REINFORCE with baseline先算A=Rt−bφ(st)，再fit baseline與update actor；正文保存A及stopgrad一致。 |
| 51 | `assets/frames/NHvSxdrDtfw/frame-000300.webp`（1280×720） | Final Rewards與Total Rewards兩圖，前者末端起伏、後者累積改善；圖說與最後一步/整局的對照一致。 |
| 52 | `assets/frames/NHvSxdrDtfw/frame-000375.webp`（1280×720） | 提交頁直接可見Python程式碼、報告範本、PDF格式、report.pdf；圖表放入PDF並非這幀顯示文字，alt改精確列項。 |
| 53 | `assets/frames/W8XF3ME8G2I/frame-003900.webp`（960×720） | 3900秒為 Learning Map：supervised、semi-supervised、unsupervised、transfer、reinforcement、structured分類關係；原alt誤寫成選函數三步驟，改為實圖主題。 |
| 54 | `assets/frames/W8XF3ME8G2I/frame-000960.webp`（960×720） | More applications 明列 helicopter、driving、data-center electricity、text generation 與兩篇文字生成研究，alt相符。 |
| 55 | `assets/slides/ml2020-rl-v4/page-048.webp`（1440×1080） | Qπ(s,a) state-action value 定義、scalar與離散多輸出兩種介面俱全，本文條件期望和Q/V表吻合。 |
| 56 | `assets/slides/ml2020-rl-v4/page-050.webp`（1440×1080） | 圖題Q-Learning、圈內互動/TD或MC估Q/新actor、argmax Qπ均可讀；講義精確稱policy improvement，三列數值已獨立核實。 |

## Notebook 的 7 張實際輸出

從目前 `notebooks/20261114-reinforcement-learning2016.ipynb` 的 image/png 輸出解碼原圖，保留原尺寸逐張開啟。熱圖使用 cell e0c098a0 目前 execution count 27 的輸出。7 張圖及其產生程式、相鄰表格均吻合，Notebook 不需修改。

| 圖 | Cell index／ID／執行次數 | 原圖尺寸 | 讀取結果 |
|---|---|---|---|
| 1 | 31／e839b6f9／17 | 1190×390 | 兩欄學習曲線、前55與完整320更新、6路線legend俱全；median和min/max陰影吻合18run資料。 |
| 2 | 33／e0c098a0／27 | 890×440 | 最新執行第27次的策略熱圖，18格百分比與正文圖一致，六行名稱及三列動作均可辨讀。 |
| 3 | 35／8857f70f／19 | 1190×350 | 3位置精確V藍線與critic橘線追蹤；終點3.5/3.75/4，seed訓練的橘線起伏同正文圖。 |
| 4 | 37／313506a0／20 | 790×339 | bandit baseline三柱 b0/bE[R]/最小trace高度3.3558/.3912/.257419；縱軸梯度變異總和正確。 |
| 5 | 39／67294c84／21 | 690×320 | 同批平均梯度比例0/.5/.6667/.75/.8；水平1標記原梯度與N>1 LOO，legend條件清楚。 |
| 6 | 43／b44b1ebc／23 | 790×340 | 折扣圖小獎水平1、長路二次式、γ=.59114垂直交線與控制表一致。 |
| 7 | 47／166dffba／25 | 1090×340 | 四估計的變異與偏差兩欄；前三bias約0、即時組.444428，順序與mechanisms儲存鍵一致。 |

原圖位於 `.qa/20261114-eighteenth-reinforcement-learning2016-peer-notebook-01.png` 至 `07.png`；逐張路徑、尺寸、cell 對應見同名 JSON。

## 數值互審一併交接

先前完成的獨立 NumPy 檢查涵蓋 18 組訓練、5,778 個 actor 狀態、5,760 次 actor 更新、960 次 critic 更新、368,640 局及 843,890 個有效 transition。未匯入作者訓練函式，也未重新訓練。

各圖的機率、期望回報、log 與直接 p 的正負梯度、baseline 單筆更新與變異、同批平均偏差、折扣交點、每步改 reward 的路線翻轉、policy improvement 三列都已重算。尤其保留了 reward-to-go 的總梯度變異 12.468178 高於整局 11.585389 的結果，圖與正文解釋一致。

完整數字與誤差見 `sources/notes/20261114-eighteenth-reinforcement-learning2016-peer-numerical.json`／`.md`；獨立程式位於 `.qa/20261114-eighteenth-reinforcement-learning2016-peer-numerical.py`。

## 交接

本次分配的 43＋7 張圖片互審完成，沒有待修圖像或數值問題。主代理可整合正式講義並完成其來源、正文及桌面／手機閱讀檢查。
