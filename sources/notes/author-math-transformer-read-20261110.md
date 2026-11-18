# Transformer 上下：來源閱讀與圖文覆核

- 作者：math_lessons；日期：2026-11-10。
- 正式講義：content/lessons/transformer-generation.json、content/lessons/seq2seq-training-decoding.json。
- 官方原課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 原影片課表項：ml2021-spring-block-020（Chinese 1、Chinese 2）；PDF 課表項：ml2021-spring-block-022。
- 後續 2022、2023、2024 課程重用相同影片；acquisition 保留 catalog 原 occurrences。
- 來源沿用已下載的原片、公開繁中字幕和既有 PDF；本輪未執行 ASR。

## 全文字幕

### Transformer（上）：n9TlOhRjYoc

- 原片：sources/video/n9TlOhRjYoc.mp4；native 960×720，47,327,349 bytes，format 398+140。
- ffprobe duration：1967.658957 秒。
- 字幕：sources/transcripts/n9TlOhRjYoc.zh-TW.json；原 VTT 同名 .vtt；影片 metadata：sources/transcripts/n9TlOhRjYoc.metadata.json。
- 884 段全部閱讀，2.18–1958.70 秒；依 1–300、301–600、601–884 分段讀完，未以搜尋命中替代全文。
- 閱讀涵蓋：seq2seq 的可變長度、ASR/翻譯、台語聲音配中文字幕及主客關係錯例、兩段 TTS、聊天/QA、樹序列化、多標籤、DETR 入口、encoder、逐位置 FFN、殘差、LayerNorm、position、pre/post norm。
- 片尾 1955、1966 秒原幀實看為 Decoder 章節過場，供上下集銜接。此處的檢查是原幀與公開字幕，未另聽取未字幕化尾音。

### Transformer（下）：N6aRv06iv2g

- 原片：sources/video/N6aRv06iv2g.mp4；native 960×720，101,027,477 bytes，format 136+140。
- ffprobe duration：3633.574603 秒。
- 字幕：sources/transcripts/N6aRv06iv2g.zh-TW.json；原 VTT 同名 .vtt；影片 metadata：sources/transcripts/N6aRv06iv2g.metadata.json。
- 1676 段全部閱讀，0.99–3658.42 秒；依 1–300、301–600、601–900、901–1200、1201–1500、1501–1676 分段讀完。
- 寫訓練篇時再次連續讀 870–1116、1117–1413、1414–1676，涵蓋 1901.95 秒至字幕末點，確認 teacher forcing、copy、guided attention、beam、抽樣、BLEU/RL、exposure bias 與 scheduled sampling 的前後脈絡。
- 公開字幕末點比影片長 24.845397 秒。1661–1667 段為結論，結束於 3632.84；1668–1676 段為課末提問和休息安排。原字幕保留原時間；教材使用的圖與連結時間全在影片長度內。
- 3628、3632 秒原幀實看皆為 Conclusion / Transformer 結構，作尾段對照。此處未聲稱有另聽取尾音。
- 字幕在 1999 秒把 BEGIN 丟給「Encoder」；上下文、原幀及後續說明指 decoder，正文依架構修正。
- 第 54 分鐘的 TTS 測試加雜訊經驗自然歸屬講者的實驗室案例，未擴寫成所有 TTS 的固定規則。

## 原投影片

- sources/pdf/ml2021-seq2seq-v9.pdf。
- sources/text/ml2021-seq2seq-v9.json；全文 60 頁閱讀。
- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/seq2seq_v9.pdf
- 1–15：任務與可變輸出；16–21：encoder、殘差、LayerNorm、pre/post norm；22–43：AT、EOS、NAT、cross-attention 與 encoder–decoder 連接；44–46：teacher forcing 與 CE；47–58：copy、guided attention、beam、sampling、BLEU/RL、exposure bias、scheduled sampling；59 結論、60 空白。
- 原片 LayerNorm 圖的分子印成 x_i′，講者口頭更正為 x_i；正文使用 (x_i−μ)/sqrt(variance+epsilon)，並完成數字手算。
- LAS 對齊熱圖是 LSTM 語音模型示例，圖說保留這個來源身分。
- PDF 可用的頁面素材沿用；兩篇採用的教學截圖全部由原影片擷取。

## 原片關鍵幀

沿用 scripts/extract_keyframes.py，原片不重下載；工具輸出 1280×960 WebP，來源 native 為 960×720。50 張候選都以 view_image 原尺寸逐張查看，依教學機制選出 41 張不同原幀，在兩篇共引用 44 次。

- 上集 17 張候選秒數：120、370、535、640、845、1090、1325、1352、1430、1510、1585、1718、1765、1825、1908、1955、1966。
- 下集 33 張候選秒數：180、300、430、510、620、720、1000、1170、1400、1468、1545、1610、1850、1910、2050、2140、2200、2355、2480、2510、2622、2765、2822、2930、2980、3070、3140、3370、3490、3545、3595、3628、3632。
- 候選清單：sources/frames/n9TlOhRjYoc.json、sources/frames/N6aRv06iv2g.json。
- 正式引用與 section/lesson 對應逐筆列於 sources/production/author-math-transformer-20261110.json。
- 主篇 28 張；訓練篇 16 張。720、2200、2980 秒在兩篇有不同銜接用途。
- 寫訓練篇時再看 2480（pointer-generator 分布混合）、2622（TTS 四種長度輸入）、3595（scheduled sampling 兩輪流程），圖說與原圖逐項對照。
- Beam 原圖只標出主要分支；實驗在 AA、BA 後加 A/B 各 0.5 以列出完整分布，正文直接交代補入條件。
- 所有圖片可點開本地大圖；figcaption 保留實際影片秒數入口。

## 補充第一手來源的實際閱讀範圍

- Attention Is All You Need，https://arxiv.org/html/1706.03762v7 ：第 3 節架構、第 5 節訓練及 6.1；核對 post-norm、目標右移、FFN、embedding sqrt(d)。
- PyTorch 2.15 Transformer 文件：形狀、bool mask=True 遮住及 source/target/memory padding mask；LayerNorm 文件：最後維度、母體變異數、epsilon、gamma/beta；TransformerEncoder 文件：enable_nested_tensor 的 dense 設定。
- Pointer-generator，https://aclanthology.org/P17-1099.pdf ：第 2.1–2.3 節，公式 1–13，尤其公式 9 的生成／複製混合與重複位置相加。
- Scheduled Sampling，https://arxiv.org/html/1506.03099v3 ：第 2.1–2.4 節、原始取樣梯度處理與排程。
- Scheduled Sampling for Transformers，https://arxiv.org/pdf/1906.07651 ：第 2 節、第 3.1 節完整兩輪流程，及 3.2 開頭；兩輪共享 decoder 參數。
- Neural Text Degeneration，https://arxiv.org/pdf/1904.09751 ：第 2.2 節及第 3.1–3.3 節，top-p/top-k/temperature。
- Sequence Level Training / MIXER，https://arxiv.org/pdf/1511.06732 ：第 3.2.1–3.2.2 節、Algorithm 1，期望 reward 與 score-function 梯度。

## 實驗與交叉覆核

- experiments/math_transformer_seq2seq.py；SHA256 3d7c8a275a71fab19ac1754db0ea38f0cdd021c5f33da306bec5c391cf022b35。
- experiments/output/math-transformer-seq2seq/results.json；SHA256 46d6bddf360d55bc820268ddc9563c23740bba5d8cbc5e587d4dafc87c1e128e。
- 15 組：LayerNorm、逐位置 FFN、causal mask、cross-attention、teacher forcing、PAD loss/梯度、NAT 聯合分布與 marginal、beam、EOS/長度分數、sampling、copy、alignment、exposure bias、sequence reward、兩層小型 encoder–decoder。
- CPU threads=2、float64、Torch 2.15.0+cpu；最後實跑 process 8dddd72e848a422b8a51cea0f32566fe，exit 0。
- Root 逐行審程式及 827 行結果檔；要求 NAT marginal 改由 joint 計算，以及 greedy IDs 精確 assert，已完成後重跑。
- 小模型固定一對資料、120 次 SGD；loss 2.708471714→0.053655887，greedy [1,2,3,4,5,6]。完整與逐前綴計算差 6.66e−16；改未來輸入的過去輸出差 0；來源 padding 在兩處遮罩時差 0。
- Root 全文逐式審主篇 17 節/10 題與訓練篇 15 節/12 題，無正文修改；正式版只補寬表的可鍵盤捲動容器。
- 主篇 144 式、訓練篇 135 式，vendored KaTeX 實際渲染通過，HTML 公式保留。
- 來源與數值覆核完成；手機、圖像放大與整站連結由 root 接續實頁驗收。
