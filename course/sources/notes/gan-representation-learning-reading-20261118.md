# GAN 表示學習 2018：來源閱讀紀錄

講義：content/lessons/gan-representation-learning-2018.json
影片：https://www.youtube.com/watch?v=sU5CG8Z0zgw
官方課表項目：mlds2018-spring-t05-r008
對應官方素材：ml2020-ganfeature、mlds2018-ganfeature-pptx
原片實際長度：2762.617324 秒（46:02.617）；課表顯示 46:03。

## 已讀來源

- sources/video/sU5CG8Z0zgw.mp4：原始下載媒體，640 × 480。
- sources/pdf/gan-representation-learning-2018.pdf：19 頁，全頁文字及原生圖像已讀。
- sources/pptx/gan-representation-learning-2018.pptx：19 張，全投影片文字及 6 張非空備註已讀。
- sources/text/gan-representation-learning-2018.txt：官方 PDF 全文。
- assets/slides/gan-representation-learning-2018/page-001.webp 至 page-019.webp：全部頁面已原生檢視，1296 × 972。
- 官方 PDF：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/GANfeature.pdf
- 官方 PPTX：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/GANfeature.pptx

## 原音轉錄

使用現有 scripts/transcribe_openai_clip.py，透過 OpenAI API 的 gpt-transcribe 執行；憑證由 C:\Users\hpisj\echoscript\.env 讀取。六段完整文字均已逐段讀完，2 秒重疊保留原始輸出。最後一段 end 使用原媒體實際 EOF。

| 檔案 | 原片範圍（秒） | 已讀內容 |
| --- | --- | --- |
| sources/transcripts/sU5CG8Z0zgw.openai-000000-000480.json | 0–480 | 開場、普通 GAN latent、拆 c/z′、code→image→code、真假訓練的作用 |
| sources/transcripts/sU5CG8Z0zgw.openai-000478-000960.json | 478–960 | InfoGAN 可解讀控制與 MNIST 展示、VAE-GAN 架構與三種影像來源 |
| sources/transcripts/sU5CG8Z0zgw.openai-000958-001440.json | 958–1440 | VAE-GAN 更新、三類判別器、BiGAN 配對及演算法 |
| sources/transcripts/sU5CG8Z0zgw.openai-001438-001920.json | 1438–1920 | BiGAN 更新方向、聯合分布、理想互逆、雙向 AE、loss 地形、鳥重建描述、Triple-GAN 開始 |
| sources/transcripts/sU5CG8Z0zgw.openai-001918-002400.json | 1918–2400 | Triple-GAN、DANN、梯度反轉與交替更新經驗、語音 AE |
| sources/transcripts/sU5CG8Z0zgw.openai-002398-002762.json | 2398–2762.617324 | 雙 encoder、speaker 距離與對抗、LibriSpeech 四格圖、片尾 |

轉錄檔保存 model、start、end 以及 API 原始結果。原音術語以官方圖與論文對照，GAN、InfoGAN、BiGAN、Triple-GAN、LibriSpeech 等名稱依來源寫回講義。

## 圖像閱讀與採用

候選原幀 93 張：0、30、60……2760 秒。來源 manifest：sources/frames/sU5CG8Z0zgw.json；.qa/contact-sheets/sU5CG8Z0zgw-1.jpg 至 -11.jpg 全部檢視。正文使用的每一張原幀，另以原生圖片逐張讀取。

正文採用原片幀 23 張，統一在 assets/frames/sU5CG8Z0zgw/：
120、210、240、270、300、510、660、690、1200、1260、1470、1560、1620、1740、2100、2160、2190、2340、2460、2550、2580、2610、2730 秒。
檔名規則 frame-六位秒數.webp，例如 frame-002580.webp。

- 120、210：普通 GAN 的變化與特性纏繞示意。
- 240、270、300、510：拆 code、加 Q、code 迴圈、影響與回推兩個方向。
- 660、690：VAE 接上 GAN，保留相同 generator。
- 1200、1260、1470、1560、1620、1740：BiGAN 單程配對、D 雙輸入、相反更新、聯合分布、理想互逆、雙向循環與 loss 地形。
- 2100、2160、2190：跨領域外觀、domain 對手、任務與領域雙分支。
- 2340、2460：原語音 AE 與 phonetic/speaker 兩路表示。
- 2550、2580：同人距離拉近、異人距離超過門檻。
- 2610：對 phonetic code 做同人／異人的對抗辨識。
- 2730：下排兩位說話者的著色比較。

正文另採用官方 PDF 第 3、5、6、7、12、14、18 頁共 7 圖，提供清楚的共享層、MNIST 結果、更新式、Triple-GAN、GRL 與語音四格圖。總計 30 圖。每圖附原片時間或 PDF 頁碼，保持原圖可放大、寬高、alt 與解讀圖說。

## 重要核對

1. InfoGAN 的 MNIST c1 為十類離散 code，展示欄位經重排；c2/c3 是連續 code。核對 https://arxiv.org/pdf/1606.03657 的 §4–5、Figure 2 與附錄 A。互資訊下界是原論文補充，正文先用課堂回推直覺講清楚。
2. VAE-GAN 的先驗 z 經 decoder 產生影像。原片公式的一個 En 筆誤由講者現場更正，官方 PDF 第 7 頁已改成 De。用 posterior 抽樣與 prior 抽樣分開命名三種影像。
3. VAE-GAN 的 reconstruction metric 來自 D 隱藏層特徵。核對 https://proceedings.mlr.press/v48/larsen16.pdf §2.1–2.3、Algorithm 1。D 由真假目標更新，特徵重建梯度經 D 回到 E/G。正文採明確定義的負對數版本說明更新方向。
4. BiGAN 定義 D 高分為編碼配對：D 提高 D(x,E(x))、降低 D(G(z),z)；E/G 反向。核對 https://arxiv.org/pdf/1605.09782 §3、Theorem 1/2、附錄 A.3–A.4。互逆結論有確定性與分布幾乎處處條件。
5. 課堂將雙向 AE 和 BiGAN 的理想對應接在一起；正文補明「可逆映射」與「配對機率」各自的條件。兩點概率例子由講義構造，沒有當作原課實驗。
6. Triple-GAN 為分類器、條件生成器與配對判別器三角色，包含真實標籤及生成標籤配對的 CE。核對 NeurIPS 2017 原論文摘要與 Figure 1。
7. DANN 的前向傳值與後向反轉依 JMLR 正式論文第 11–13 頁式 (10)–(17)。原 PDF 引用作者名單不完整，來源使用 Ganin 等人的正式出版資訊。講者的交替更新穩定度觀察以當時實作經驗敘述。
8. 語音展示的詞彙為 EAT、SIT、STAND、RUN、WALK、TALK；上排依詞彙著色，下排依兩位 speaker 著色；左 z、右 e。speaker classifier 讀取兩個 phonetic code，判同人／異人。
9. 最後一頁是投影片勘誤致謝，沒有新增演算法內容。

## 可重算的教學例

- InfoGAN：−log(0.1)=2.302585，−log(0.8)=0.223144。
- 一維 Gaussian KL：μ=1、σ=1 得 0.5；μ=0、σ=1 得 0。
- 模糊直覺的等機率像素 MSE：預測 0、0.5、1 的平均誤差分別 0.5、0.25、0.5。
- BiGAN 第一例：影像與 code 邊際各半，錯位配對讓 P/Q 支撐完全分開。
- BiGAN 第二例：P 配對機率 0.9/0.1，Q 為 0.5/0.5；D* 為 9/14 與 1/6。
- DANN：task gradient=2、domain gradient=3、λ=0.5，總梯度=0.5；θ=1、η=0.1 更新為 0.95。
- Speaker contrastive loss 的具體版本：m=1、d=0.2，same loss=0.04、different loss=0.64；different d=1.4 時為 0。此式是把課堂距離要求具體化的教學寫法。

以上數值已用專案 Python 實算。正文 calculate-the-losses 的完整程式區塊另外直接執行，輸出 (A,0)=0.642857、(B,1)=0.166667、gradient=0.5、theta=0.95。

## 成品

28 節、30 圖、11 題單選題。已開啟並核對每張正文圖片的實際尺寸與檔案路徑，皆符合 img width/height；所有圖片有 alt，先備與相關講義 ID 均存在。整合與正式頁面檢視由 root 接續。
