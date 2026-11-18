# ML 2026 HW3 推論加速作業：來源閱讀與驗證

更新：2026-11-10
作者：official_catalog
講義：content/lessons/fast-inference-workshop.json
影片：https://www.youtube.com/watch?v=rXfp9Yo5HwU
官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php
投影片：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw3.pdf
Notebook：https://colab.research.google.com/drive/1vZNo6_PlaP2fvMqr3g5KoQA0rN79m24O?usp=sharing

## 閱讀範圍

- 完整影片 00:00–32:28，下載檔 sources/video/rXfp9Yo5HwU.mp4，來源 metadata 的 duration=1948 秒。
- 原影片沒有公開字幕；使用 faster-whisper small、CPU int8、4 threads，由原音訊產生 sources/transcripts/rXfp9Yo5HwU.asr.json。
- ASR 共 65 cues，音訊長 1948.253 秒；第一段 4.4 秒，末段 1948.25 秒。0–4.4 秒為開場靜音。全文先讀 0–39，再讀 40–64，全部讀完。
- ASR 專有名詞以 PDF、notebook 與實際原幀核對，包含 speculative decoding、FlashAttention、vLLM、Gemma、gamma、KV Cache、NVTOP。
- 投影片 sources/pdf/ml2026-hw3.pdf：全部 63 頁。前段作業說明、論文與實驗概要；21–41 為題目，43–63 是英文對照。
- 官方 notebook sources/code/ml2026-hw3.ipynb：全部 40 個 cells，索引 0–39 的 source 全文讀完；抽出文字另存 sources/code/ml2026-hw3-source.txt。
- 同步閱讀兩篇原論文的演算法與成本分析：2211.17192v2 Algorithm 1、第 3 節；2205.14135v2 Algorithm 1、I/O analysis、Theorem 2。
- vLLM 文件使用對應作業的 v0.6.3：APC Introduction、Implementation、Engine Arguments 的 CPU offload、swap space、block size 與記憶體參數。

## 影片完整內容對照

| 時間 | 來源內容 | 講義處理 |
|---|---|---|
| 00:04–01:58 | 作業安排、20 題與繳交 | 導言保留官方課表與 notebook 入口 |
| 01:59–03:25 | Speculative、FlashAttention 論文閱讀 | 來源抽屜與對應演算法連結 |
| 03:25–04:07 | Code TODO 與實驗項目 | 導言實驗對照 |
| 04:07–05:37 | 猜中一個 token 的加速例 | draft-verify |
| 05:37–07:05 | 第二個草稿被拒絕、保留已接受前綴 | draft-verify |
| 07:05–08:53 | Flash 的 fused kernel、分塊 | io-loops；基礎推導連到 flash-attention |
| 08:53–12:24 | 標準與 Flash 的陣列讀寫、雙層迴圈 | io-loops |
| 12:24–12:53 | 投影片 I/O 總量摘要 | 正文對照原碼指出漏算外層 Tc |
| 12:53–13:53 | vLLM 組合多種推論優化 | start、prefix、offload |
| 13:53–16:39 | 作業作答安排與公告 | 保留官方入口 |
| 16:39–18:25 | 題目中的 draft/approximation model 用語 | residual 就近定義 p、q |
| 18:25–19:52 | Notebook 複製、不同段落重開 runtime、模型載入 | start |
| 19:52–20:23 | 手寫 residual 差分 TODO | residual |
| 20:23–20:52 | alpha 的定義 | gamma |
| 20:52–21:55 | normal/simple prompt、接受率與時間 | gamma |
| 21:55–23:26 | HF benchmark 的兩種輸入、不同硬體曲線 | benchmark |
| 23:26–24:25 | Flash N、d 與初始化 | io-loops |
| 24:26–25:56 | 標準／分塊 I/O counter | io-loops |
| 25:56–27:29 | FLOPs、bytes 與 N=2048 時間估算 | units-time |
| 27:29–28:28 | vLLM 相同長文件多題 | prefix |
| 28:28–28:56 | 文件前後加空白的 prefix 實驗 | prefix |
| 28:56–30:30 | CPU offload、KV blocks、RAM/GPU RAM | offload |
| 30:30–32:16 | NVTOP 觀察 GPU 使用率 | benchmark |
| 32:16–32:28 | 結語，沒有新增問答 | 全片讀完 |

## 原幀檢視

擷取 49 個候選原幀，存 sources/frames/rXfp9Yo5HwU.json；接觸表位於 .qa/contact-sheets/。
前 42 個候選接觸表已檢視；補抓的 1217、1500、1550 秒另以原尺寸檢視。
正文引用的 18 個影格全部逐張以原尺寸檢視，圖說按該影格內容寫：
1150、320、370、1205、1217、1265、1295、1390、1440、660、1550、765、1480、1625、1700、1715、1800、1785 秒。
剔除安裝 log、重複投影片、純隨機 tensor dump，以及沒有展示對應步驟的候選幀。

## 原始 cell 與驗證

以下 cell 編號以 notebook JSON 的 0-based 索引計。

- cell 7：manual_speculative_step_causal 與生成 wrapper；p=target、q=draft。原始 TODO diff 空白；原 notebook 原封保存。
- cell 8–9：整理文章與照抄文章的 prompt、manual gamma=6，max_new_tokens=64。
- cell 11–12：HF benchmark，target Gemma 3 1B、assistant 270M；γ=1..10；短數字 prompt 64 tokens、長文章分行 128 tokens。同步 CUDA 計時已有，warmup 僅 target，每點單次執行，未保存實際 output token 數。
- cell 17：standard_attention_with_io_count，read=3Nd+2N²，write=Nd+2N²。
- cell 20：flash_attention_with_io_count，K/V 外層、Q/O/l/m 內層，Bc=M//(4d)，Br=min(Bc,d)。
- cell 23–25：N 掃描與加法估時模型。
- cell 28：vLLM 0.6.3.post1、Transformers 4.47.1。
- cell 32：同一長文件四個問題，enable_prefix_caching=True。
- cell 35：相同 prompt、文件前加空白、文件後加空白。
- cell 38：CPU offload、KV allocation 計算、10 prompt 的實際 output tokens / duration。

### 實際執行 1：數學與計數

程式：experiments/fast_inference_workshop.py
執行：.venv/Scripts/python.exe experiments/fast_inference_workshop.py
結果：experiments/output/fast-inference-workshop/results.json

- p=[.5,.3,.2]、q=[.2,.5,.3]；接受質量 [.2,.3,.2]，修正分布 [1,0,0]，精確輸出 [.5,.3,.2]。
- 固定 seed=20261110，100000 次抽樣結果 [.50031,.29926,.20043]。
- γ=4，接受數 [4,1,0]：採用草稿/全部草稿=5/12，接受候選/實際驗證=5/7。
- 理想化速度模型 E[tokens]=sum(alpha**i, i=0..gamma)，時間成本 1+gamma*c，c=.1；表格完整輸出保存。
- N=1024,d=64,M=64000 元素：standard read=2293760, write=2162688；Flash read=796672,write=405504,total=1202176。
- M=16000 元素（64000 bytes）時：Bc=62,Br=62,Tc=17，Flash total=3610624。
- N=2048 原 M 設定：估算標準 .350884599 ms、Flash .184691800 ms，比值 1.899838529。
- Prefix 表是明確 token ID 算例，文件 80 tokens、問題 2 tokens，區塊 16；未把文字空白直接假定成某個 tokenizer 結果。

### 實際執行 2：官方原碼反例與輸出一致性

程式：experiments/fast_inference_notebook_check.py
執行：.qa/torch-env/Scripts/python.exe experiments/fast_inference_notebook_check.py
結果：experiments/output/fast-inference-workshop/notebook-check.json
修正 cell：experiments/output/fast-inference-workshop/corrected-manual-cell.py

- 原碼只在記憶體中補 diff=clamp(p−q,0)，沒有修改官方 ipynb。
- Greedy 反例 p=[.4,.6],q=[.9,.1],gamma=1：原碼 new_token_ids=[0,1],accepted=1；修正版 [1],accepted=0。
- Temperature=2 反例：target 原分布 [.8,.2]，預期溫度後 [2/3,1/3]。原碼 10000 次為 [8056,1944]；修正版 [6698,3302]。
- 修正內容：target logits 先除 temperature；greedy 按 target argmax 比對；greedy rejection 用 target argmax 替補。
- corrected-manual-cell.py 保留來源 wrapper 結構。本次程式比較集中在上述接受規則與溫度分支。
- Attention source cell 在 CPU 跑 N=17/64/1024，torch.allclose(atol=2e-5,rtol=2e-4) 全過；最大絕對差約 7.15e-7、9.54e-7、6.08e-6；N=1024 counters 與手算一致。
- 本機沒有跑 Gemma 完整 GPU benchmark，也沒有安裝／執行 vLLM 的 GPU 實驗；正文將原片曲線標為助教當次示範，將理論時間標為課堂模型，CPU 驗證結果則標明執行方式。

## 需要整合者處理

- 交叉校閱正文與頁面顯示後，再合併 sources/notes/catalog-fast-inference-integration.json 中的逐片進度建議。
- 共用 catalog、renderer、build 與其他作者講義由 root 整合；本作者未修改它們。
- 本作者另回頭核對官方歷年課程入口；既有 catalog 已覆蓋 24 個課程，優先投入 HW3 實作內容，不重建索引。
