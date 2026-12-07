# 2017 Spring 原課口述與原幀補齊

## 閱讀路線

### Ensemble of GAN

- 影片： https://www.youtube.com/watch?v=1DlTX9srmvE
- 講義： `sources/drafts/gan-ensemble-2017.json`
- 官課列： `mlds2017-spring-t01-r017`
- 全片長度： 495.537052 秒；兩段 gpt-transcribe 全文已讀。
- 候選幀： 56；入文原幀： 40, 110, 180, 340, 430, 470, 480, 486 秒。

- 0 秒入口：訓練卡住時想到 ensemble；保留多位或多時刻生成器。 對應 `why-a-group`。
- 30 秒入口：CIFAR-10 整批偏綠／偏藍，品質觀感相近而生成樣式隨訓練移動；200 latent、epoch 72/73 的精確條件接原論文。 對應 `why-a-group`, `same-noise-different-time`。
- 100 秒入口：學生提供三組人臉，整批膚色與色調傾向不同；用多個 checkpoint 保留不同樣式。 對應 `why-a-group`, `self-ensemble`。
- 160 秒入口：五組獨立 GAN；生成時先隨機挑 G，再取 latent。Self 在同一訓練路徑存不同 iteration 的參數。 對應 `standard-ensemble`, `self-ensemble`, `mixture-means-sampling`。
- 230 秒入口：G1 產生假圖，D 比較真假，再挑高分真圖訓練下一組；高分真圖對應當前生成不足的區域。 對應 `cascade-gate`。
- 310 秒入口：訓練時 D1/G1、D2/G2；測試改 D1/G2、D2/G1。口頭勝負例子接回 r_test 接近 1 的比較條件。 對應 `from-judges-to-opponents`, `gam-two-ratios`, `gam-worked-example`。
- 410 秒入口：悟空是 G、師父是 D；時間由上往下，G1 遇 D1→D3→D4；每隔若干更新換配對，保留不同對手學到的判別方式。 對應 `gap-swap`, `gap-one-round`。
- 466 秒入口：講者用 R15 與 25 Gaussian 的二維結果說明減少 mode collapse；正文按原圖讀各團質量與距離。 對應 `gap-toy-data`, `gap-results`。
- 477 秒入口：MIX 曲線與人臉比較；最後列 MAGAN、MAD-GAN、Message Passing、AdaGAN、Unrolled。右側 GoGAN 圖依原論文識別。 對應 `mix-images`, `further-reading-map`, `source-route`。

### Video Generation by GAN

- 影片： https://www.youtube.com/watch?v=TN8cJiomk_k
- 講義： `sources/drafts/gan-video-generation-2017.json`
- 官課列： `mlds2017-spring-t01-r020`
- 全片長度： 383.338231 秒；兩段 gpt-transcribe 全文已讀。
- 候選幀： 59；入文原幀： 30, 50, 70, 100, 250, 300, 350 秒。

- 0 秒入口：回應 GAN 能否生成影片；從已知過去畫面預測下一張。 對應 `watch-next-frame`。
- 20 秒入口：先放四幀歷史進 G，再產生下一幀。 對應 `conditional-input`。
- 40 秒入口：D 看所有過去畫面與最後候選；生成幀取代最後真實幀，訓練 G 讓配對看來真實。 對應 `conditional-input`, `conditional-discriminator`。
- 70 秒入口：講者從 EBGAN 的低能量為真切回機率／critic 分數；正文依各自輸出定義寫更新方向。 對應 `two-objectives`。
- 100 秒入口：真實影片提供下一張 target，距離損失與對抗訊號一起訓練 G。 對應 `conditional-input`, `two-objectives`, `combined-loss`。
- 120 秒入口：直走的人可能左轉或右轉；逐像素平均會像兩個方向同時出現。正文銜接原本無 z 的確定式 G 與條件平均手算。 對應 `two-valid-futures`, `mse-conditional-mean`, `deterministic-future`。
- 185 秒入口：模擬器可供大量影片；GitHub 入口；NonAdv 角色重影、彩色拖尾。保留原 GIF 的逐步展示與歷史程式梯度圖分析。 對應 `rainbow-failure`, `recursive-window`, `read-the-old-graph`。
- 224 秒入口：上下兩案例，每排 GT／Adversarial／NonAdversarial；講者更正 row→column，也指出 adversarial 仍有角色消失。 對應 `comparison-central-sprites`, `comparison-turn`。
- 274 秒入口：LR→HR；G 接 LR、D 只看 HR。圖印 CVPR2016，正式發表2017，正文精確標註。 對應 `srgan-why`, `srgan-four-columns`。
- 316 秒入口：合成語音過度平滑的動機；Kaneko postfilter 與 Saito 聲學模型對抗訓練分別展開。最後 360–383.338231 秒完整續讀。 對應 `speech-two-places`, `kaneko-spectral-texture`, `saito-acoustic-path`。

## 本輪覆核

兩篇既有正文 81＋60 節、全部 117＋100 題已完整讀回。Ensemble 第 23 題將 D 的 loss 明確寫為 −F，即真實與生成 BCE 之和。Saito 書目名稱依實讀 PDF 第 1 頁更正。新原課的 19 個新／改節與 15 原幀由另一位作者全文、逐圖互審；之後依原論文 peer 補正 GAP Algorithm 1 圖說、MIX 的 V±ε 與 2ε 換算、定量比較的類別標籤條件和結論頁碼。

精確片段界限與原幀秒數保存在 coverage.json；章節連結是該段解說的播放入口。既有論文與訓練的分工、獨立覆核範圍寫在 handoff 和 content-peer，不改動既有實算權重與結果。

## 重產本輪正文

`python .qa/20261121-spring2017-ensemble-video-original-author.py`

腳本讀取同 prefix 的 author-patch.json，更新兩份作者 draft。新口述的原始音檔／STT 與原幀均已快取。
