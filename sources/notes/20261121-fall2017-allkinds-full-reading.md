# All kinds of GAN 完整課堂：作者閱讀與交接

## 已交出的內容

- 新講義：`gan-stacking-ensemble-2018`，24 節、7 題。
- 表示學習補章：DRNET 6 節、4 題，插在 `dann-gradient` 後。
- 非配對轉換補章：CoGAN／UNIT／DTN 9 節、4 題，插在 `shared-parameters` 後。
- 課堂上下文補章：EBGAN 1 節、評估 2 節。
- 合計 42 節、15 題，正文放入 16 張影片原幀與 2 張原論文圖。
- Notebook 17 格，其中 8 格程式已執行並保留輸出。
- 全堂 54 段時間範圍連續覆蓋 0–9168.166893 秒，對應到既有或新增的具體章節。

四份稿都在 `sources/drafts/20261121-fall2017-allkinds-full-*.json`。新講義仍是 draft；root 負責獨立內容審查、canonical 插入與網站檢視。

## 官方課程來源

官方課表：

https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html

原始課表存本：

`sources/pages/20261120-mlds2017fall-syllabus.html`

課表列：`mlds2017-fall-original-syllabus-r033`。Fall 2017 課程在 2018-01-04 的 All kinds of GANs 完整錄影：

https://www.youtube.com/watch?v=iSTH6RjfsGg

官方講義：

https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/180104+180108_MoreGAN.pdf

本機：

`sources/pdf/mlds2017-fall-all-kinds-gan.pdf`

完整影片：

`sources/video/iSTH6RjfsGg.mp4`

ffprobe 長度為 9168.166893 秒，影像 960×720。課表的 Jan 4 / Jan 8 共用 MoreGAN PDF；本次處理 Jan 4 的 Thursday video。

## 原音與畫面閱讀

音訊由既有 `.qa/transcribe-mlds2017gan.py` 呼叫 OpenAI Audio API，模型欄位記錄為 `gpt-transcribe`。沿用 EchoScript 的環境設定，未輸出憑證。

26 段轉錄全部讀過。各段起點為 0、360、720……9000 秒，前 25 段每段 365 秒，尾段到實際 EOF；段間保留 5 秒重疊。逐字稿檔案為：

`sources/transcripts/iSTH6RjfsGg.openai-<start>-<end>.json`

原 acquisition/STT 自動紀錄的 `complete_unread` 是工具產檔時的狀態；本筆作者閱讀以 coverage 中的 `author_read_complete` 與本文件記錄。

影像檢視：

- 459 張每 20 秒的基線幀，51 張接觸表全部原生檢視。
- 補抽 115 個時間點，其中 4 個與基線重複；不同原幀合計 570 張。
- 13 張密集幀接觸表全部原生檢視。
- 原 PDF 全 87 頁文字讀完，22 張 PDF 接觸表全部原生檢視。
- 正文使用的 18 張圖片全部另開原生單張檢視，確認標籤、箭頭與尺寸。
- 補抽的 6126–6154、8070–8098、8910–8940 秒涵蓋快速換頁與動畫；另針對 f-GAN 直線族、GP 與 code 路徑加入時間點。

幀清單：

`sources/frames/20261121-fall2017-allkinds-full-iSTH6RjfsGg.json`

其中每張記錄實際秒數、路徑，以及是否進入新正文。

## 原論文閱讀範圍

| 原論文 | 使用版本 | 實際逐頁閱讀 |
|---|---|---|
| StackGAN | arXiv 1612.03242 v2 | 第 1–5 頁 |
| StackGAN++ | arXiv 1710.10916 v1 | 第 1–7 頁 |
| Progressive Growing of GANs | arXiv 1710.10196 v2，2017-11-03 | 第 1–4 頁；第 3 頁原圖另開檢視 |
| Generative Adversarial Parallelization | arXiv 1612.04021 v1 | 第 1–4 頁 |
| Unrolled GAN | arXiv 1611.02163 v3 | 第 2–5 頁 |
| DRNET | arXiv 1705.10915 v1 | 第 1–6 頁；第 4 頁原圖另開檢視 |
| CoGAN | arXiv 1606.07536 v1 | 第 1–8 頁 |
| UNIT | arXiv 1703.00848 v4，2017-10-09 | 第 2–4 頁；另對照既有 v6 第 1–4 頁 |
| DTN | arXiv 1611.02200 v1 | 第 2–5 頁 |
| Are GANs Created Equal? | arXiv 1711.10337 v1 | 第 1–7 頁；第 7 頁原圖另開檢視 |

每篇的本機 PDF、官方 URL 與精確使用範圍，都已列入各 payload 的 sources 欄位。PGGAN 與 UNIT 使用上課當時已公開的版本；v6 UNIT 的比對用於確認早期公式參數列的筆誤。

## 既有教材如何接住整堂課

已閱讀既有章節，原有推導與新錄影重合的部分以 coverage 連回：

- `improved-gan-2017`：f-divergence、Fenchel conjugate、KL/reverse KL 的受限高斯例子、Wasserstein、weight clipping、gradient penalty、固定假分布的 critic 圖與六種架構比較。
- `gan-wasserstein`：EBGAN 的 AE、pretraining、margin、更新與兩條梯度。
- `gan-representation-learning-2018`：InfoGAN、VAE-GAN、BiGAN、Triple-GAN、DANN。
- `gan-unsupervised-conditional-2018`：CycleGAN／DiscoGAN／DualGAN、共同 latent、XGAN、StarGAN 與 mask。
- `gan-evaluation-2017`：likelihood、KDE、1%／99% mixture、IS、missing mode 與 nearest neighbor。
- `gan-evaluation-2018`、`gan-evaluation-conditional`：IS、FID、固定預算比較、A–Z 與 MM／NS 目標。

新稿集中補原庫較少展開的 StackGAN、StackGAN++、Progressive GAN、GAP、Unrolled、DRNET、CoGAN、UNIT、DTN。另保留完整錄影特有的 EBGAN 個人實驗經驗、CIFAR-10 曲線解讀，以及《獵人》能力範圍的比較比喻。

## 對照時修正的地方

1. 影片先講 Feature Extraction，再回 Style Transfer；coverage 按影片順序，PDF 頁碼另外記。
2. 原片 6150 秒 Unrolled 圖的三列是 0、1、2 次展開。密集原幀已確認。
3. GAP 圖有重複的 D 標籤。新稿用 Algorithm 1 的一對一交換表重列。
4. VAE-GAN 原 PDF 先驗 z 生成影像那行寫成 En(z)；既有正文採 De(z)。
5. InfoGAN 的 c1 是離散類別 code；既有正文已對回原論文。
6. BiGAN 的理想互逆條件沿用既有正文的「幾乎處處」範圍。
7. IS 投影片省略平均與 exp；正文使用標準 IS 公式。
8. 1% 好模型混合例的一般結論是 likelihood 下界；noise 在測試點密度為 0 時才等於課堂簡化的差值。
9. 評估圖上的 FIT 為 FID。原論文的 100 組 hyperparameter 搜尋和另做 50 種初始化分開敘述。
10. UNIT v4 輸出域 1 的 GAN 項，在左側參數列的 encoder 下標有筆誤。按式中 q2 與資料流寫成 E2、G1、D1。
11. DRNET encoder 的 target 0.5 按原式寫成同片配對上的 uniform-target cross entropy；C 的訓練仍包含同片正例與異片負例。
12. StarGAN 的詳細步驟、PDF 第 84 頁 nearest-neighbor 圖，按原 PDF 與既有原論文對照補足。coverage 記錄影片停留的程度。
13. 學生在 UNIT 段的提問音訊沒有形成可辨識內容；新稿直接把可讀的方法接回論文，沒有補造對話。
14. Lucic 早期表格的 loss 正負號以既有各方法正文為準；新增評估章節使用曲線與搜尋分布的解讀。

## 已完成的作者檢查

- 42 個新增 section 的 HTML 標籤配對、圖檔與檔案連結、課內連結、圖片尺寸與 alt。
- 229 個內文公式以專案現有 KaTeX 執行 renderToString，0 個錯誤。
- 54 段 coverage 連續覆蓋全長，所有目標 section id 已對回 canonical 或作者稿。
- 18 張入文圖均有獨立原生檢視紀錄。
- Notebook 共 17 格，8 格程式全部實跑並保留輸出，0 個 error output。
- 實算 CA KL=2.125；fade-in=0.2/0.35/0.5/0.65/0.8。
- Unrolled 直接梯度=0.5、response=0.25、總梯度=0.75；g 更新為 0.925，detach 版本為 0.95。
- DRNET q=0.1/0.9 時的 uniform-target loss=1.2039728；q=0.5 時=0.6931472。
- UNIT 一維 mean=2、covariance=I 的 KL=2。
- DTN D loss=1.0906441190、G adversarial loss=3.5065578973。

紀錄：

- `sources/notes/20261121-fall2017-allkinds-full-author-qa.json`
- `sources/notes/20261121-fall2017-allkinds-full-katex-qa.json`
- `sources/notes/20261121-fall2017-allkinds-full-math-results.json`

圖片、表格採語意 HTML；圖有固有尺寸、lazy loading、async decoding 與具體圖說，延用現有站點版面。文字依 im-human 與 video-to-illustrated-lesson 的教材模式，從問題、資料流、口述例子接到公式與運算。

## root 整合順序

1. 對新講義與三份 addition payload 做獨立內容／公式審查。
2. 依 insert_after 插入 section，按 source id 去重追加來源；保留目前 canonical 其他修改。
3. 新講義由 draft 經 root 審查後進入 catalog。
4. 將本次完整來源的閱讀與覆蓋狀態接到 production；原自動 STT 記錄另有 acquisition 時的 complete_unread 狀態。
5. 網站 build 與實際版面檢視由 root 執行。

本 child 沒有改 canonical、catalog、production、README、PROJECT_NOTES、app/data，也沒有操作 browser、commit 或 push。
