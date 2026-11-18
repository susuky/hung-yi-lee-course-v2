# Q-learning Advanced Tips：來源閱讀與採圖紀錄

## 交付範圍

- 影片：2-zGCx4iv_k，DRL Lecture 4: Q-learning (Advanced Tips)，原檔 2310.199728 秒，640×480。
- 新講義 ID：q-learning-advanced-2018。
- 正文：29 節、40 題；23 張原片幀、6 張實算圖。
- 接在 q-learning-dqn-2018 後，基本 target/replay/ε-greedy 只作銜接；六項進階機制由本篇展開。
- 草稿：sources/notes/20261114-fourth-qlearning-tips.lesson.json。

## 全片閱讀

creator 繁中字幕 sources/transcripts/2-zGCx4iv_k.zh-TW.json 共618 cues，完整讀取0–209、210–419、420–617，涵蓋0–2309.86秒。原片完整下載，並按概念及畫面變化抽取原幀。

三段字幕以「白板解說／Demo」省略的部分，從原片音軌以既有CUDA環境 medium/float16補讀；process b540bd7bab2f43b3b6f962def6a4bf38 已完成 exit 0、輸出全數讀完：
- 585–680秒，33 cues，sources/transcripts/rechecks/2-zGCx4iv_k-000585-000680.json。
- 1540–1590秒，24 cues，sources/transcripts/rechecks/2-zGCx4iv_k-001540-001590.json。
- 1844–2027秒，58 cues，sources/transcripts/rechecks/2-zGCx4iv_k-001844-002027.json。

### 內容覆蓋

| 時間 | 內容 | 講義處理 |
|---|---|---|
| 0:00–3:16 | Double估值曲線 | 同色估值曲線對照實際回報水平線 |
| 3:16–8:17 | max選擇偏差、兩份Q | 16誤差向量／256配對完整枚舉，7.3與6.4 target |
| 8:18–16:30 | dueling架構、表格、減平均 | 還原四狀態表，u=(7,3,2)，真實共同SGD更新 |
| 16:34–18:01 | prioritized replay | 抽樣與importance weights各自計算 |
| 18:01–20:44 | multi-step | 三步6.085、終止2.44、reward variance與off-policy中段 |
| 20:46–26:25 | parameter noise與跑步Demo | 分列Plappert整局固定、Fortunato更新後重抽，48幀中的跑步時序採圖 |
| 26:25–30:45 | distributional Q與15輸出 | 三動作五atom、均值與方差、per-action softmax |
| 30:46–33:44 | Atari分布Demo | 1885、1940、2018秒：得分機會、剩餘回報、近0高峰 |
| 33:44–38:29 | Rainbow與消融 | 六項組合、57款中位數、range與Double交互作用 |
| 38:29–38:30 | 結尾 | 全片讀至結束 |

## 原尺寸檢圖

下列48張均以原尺寸640×480逐張查看，每批最多3張：
45, 135, 176, 258, 325, 404, 451, 550, 608, 642, 672, 726, 771, 814, 881, 948, 987, 1015, 1064, 1133, 1190, 1285, 1331, 1450, 1508, 1550, 1565, 1590, 1636, 1668, 1738, 1780, 1820, 1855, 1885, 1910, 1940, 1955, 1962, 1970, 2005, 2018, 2040, 2090, 2145, 2179, 2230, 2275。

採用23張：
135, 258, 451, 550, 726, 771, 814, 881, 987, 1064, 1133, 1190, 1285, 1508, 1550, 1565, 1668, 1738, 1885, 1940, 2018, 2040, 2179。

選圖理由：
- Double曲線取135秒；其餘相同曲線、僅指標位置不同者省略。
- 325與404秒動畫中段由451秒含Target Network的完整狀態取代。
- 白板語音段608／642／672秒的畫面仍是相同架構圖；採550秒配計算補足。
- dueling表格保留726→771→814→881的推進；987秒保留減平均結果與V=1。
- 1015與1855秒有選單覆蓋，改採1064、1885秒。
- HalfCheetah保留1550與1565秒的前後姿勢。
- C51風險段補抽1955、1962、2018秒，採2018秒，近0高峰最清楚。
- Rainbow比較及消融各保留一張完整原圖。
- 官方PDF26、27頁另以1440×1080原尺寸看過，為影片嵌入預覽的暗色熱圖，未採入正文。

原幀清單：sources/frames/2-zGCx4iv_k.json。
六張實算圖皆已原尺寸逐張檢視，無遮擋或裁切。

## 官方教材與原始論文

- sources/pdf/ml2020-qlearning-v2.pdf：43頁文字全讀，進階主線20–37頁。
- sources/slides/mlds2018-qlearning-v2.pptx：43張文字與全部講者備註全讀。
- sources/text/mlds2018-qlearning-v2-pptx.json：講者備註依各slide relationship配頁；有內容的notes包括3、6、11、15、23、30、31、41頁。
- Double DQN arXiv1509.06461v3：第1–5頁。
- Dueling PMLR2016：第2–5頁。
- PER arXiv1511.05952：第4–5頁與Algorithm1。
- Parameter Space Noise arXiv1706.01905：第2–4頁。
- Noisy Networks arXiv1706.10295：第3–5頁。
- C51 PMLR2017：第3–6頁。
- Rainbow arXiv1710.02298v1：第1–4、6–7頁。
- OpenAI Better exploration with parameter noise：完整研究介紹正文。

### 講義採用的精確定義

1. Double 使用online選動作、target給分，target仍週期複製；枚舉例子清楚交代獨立誤差假設與線性混合設定。
2. dueling raw u=(7,3,2)減均值後是(3,−1,−2)。V按mean aggregation定義為動作Q算術平均；策略加權值另算3.1。
3. n表示實際放入的reward個數；原課t到t+N共有N+1項。
4. Plappert episode固定擾動與Fortunato NoisyNet每次最佳化後重抽分列，HalfCheetah Demo對應前者。
5. C51學回報分布，原方法決策按均值；端點截斷保留機率質量，正好落在格點的質量完整加入該格。
6. Rainbow使用KL priority與distributional dueling；A3C為比較線，六項中的對應元件為multi-step。
7. 上界造成低估與Double消融效果的關係標明為Rainbow原論文提出的實驗解釋。

## 數值與執行

- Notebook：notebooks/20261114-qlearning-tips.ipynb，15程式格實際執行，內嵌6張PNG。
- 腳本：experiments/20261114-qlearning-tips.py。
- 完整結果：experiments/output/20261114-qlearning-tips/results.json。
- 256配對：max平均2.875、獨立評分2。
- dueling：loss 1→0.09，未觀察動作−2→−1.6。
- PER：期望梯度1.25→未加權3.4→原始IS1.25；除最大權重後1/3。
- 4096局探索：逐步獨立成功58局、整局固定偏好2069局。
- C51 200步：CE 1.609437912→1.379123141，KL 4.271863014e−7。
- mini Rainbow：80參數、兩筆指定batch；加權CE 0.521261822→0.506178510，兩筆KL同降。
- alpha與terminated可直接改；entropy採0log0=0定義，方便改成含零質量的target。

## 作者檢閱

完整正文已回讀；40題逐項核對算例及答案。
既有KaTeX helper：24個公式可render，0錯誤。
29張圖皆有正確width/height；首圖eager。
14個表格皆有caption、thead、th scope與可鍵盤捲動wrapper；所有pre有tabindex=0。
49個本地引用路徑全部存在。
q-learning-dqn-2018由Basic作者同期製作，正式整合時一併加入，其他related已存在。
獨立互審、正式合併與真實桌機／手機UI由團隊續接。
