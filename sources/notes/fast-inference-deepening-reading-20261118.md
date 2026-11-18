# ML2026 HW3 補深讀源與實作記錄

日期：2026-11-18
課文：`content/lessons/fast-inference-workshop.json`
本次負責：lesson_inventory；同儕審查交由 official_sources 與 root。

## 已完成的正文增量

原有 11 節與 8 題保留。本次新增 15 節、14 題，在 gamma、units-time、prefix、offload 四節加上推導或實算；完成後共 26 節、22 題。
新增內容涵蓋 Q1–Q10 的論文概念、logits 對齊、接受分布與 residual 的質量重建、逐步拒絕流程、temperature / greedy、EOS 與長度預算、LLMA、SpecInfer、計時分母、online softmax、backward 重算、FA2、FA3 與 FP8、非整除 I/O、KV 容量。
所有新例子以「教學例」「計算例」標明；原影片的硬體結果沿用原幀與當時參數。

## 原始課程材料實讀範圍

- `sources/transcripts/rXfp9Yo5HwU.asr.json`：全部 65 段，4.4–1948.25 秒；既有 faster-whisper small / int8 CPU 產物。本次逐段通讀，沒有再做 STT。
- `sources/pdf/ml2026-hw3.pdf`、`sources/text/ml2026-hw3.json`：完整 63 頁，含作業規則、Q1–Q20、中英題目與三組實作。
- `sources/code/ml2026-hw3.ipynb`：全部 40 個 cells，索引 0–39。
- 原有課文全部 11 節、8 題。
- `experiments/fast_inference_workshop.py`、`experiments/fast_inference_notebook_check.py`：全部 source；既有 notebook 校正實驗保留。

原始來源：
- https://www.youtube.com/watch?v=rXfp9Yo5HwU
- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw3.pdf
- https://colab.research.google.com/drive/1vZNo6_PlaP2fvMqr3g5KoQA0rN79m24O?usp=sharing

## 論文與官方程式文件實讀範圍

- Leviathan, Fast Inference from Transformers via Speculative Decoding：§2–§3.6，包括 Algorithm 1、接受率、期望 token 數、理想速度模型。https://arxiv.org/html/2211.17192v2
- Chen, Accelerating Large Language Model Decoding with Speculative Sampling：PDF 第 1–8、11 頁，包括 Algorithm 2、條件前文、draft 選擇、實驗與 Theorem 1 證明。PDF：`sources/papers/hw3-deepening-20261118/specsampling.pdf`。https://arxiv.org/pdf/2302.01318v1
- FlashAttention：PDF 第 4–6、18–22 頁；前向、online softmax、backward / recomputation、dropout mask 重建、I/O theorem 與下界。PDF：`sources/papers/flash-attention-2205.14135v2.pdf`。https://arxiv.org/pdf/2205.14135v2
- FlashAttention-2：PDF 第 1–10 頁；forward/backward、§3.1–3.3、Figure 2/3、實驗條件。PDF：`sources/papers/hw3-deepening-20261118/flash2.pdf`。https://arxiv.org/pdf/2307.08691
- FlashAttention-3 v2：PDF 第 1–10 頁；Hopper 階層、TMA/WGMMA、pingpong、兩階段 pipeline、FP8 layout、block quantization、incoherent processing。PDF：`sources/papers/hw3-deepening-20261118/flash3.pdf`。https://arxiv.org/pdf/2407.08608v2
- LLMA：PDF 第 1–5 頁，§2、Algorithm 1/2、Figure 1/2 與三種使用情境。PDF：`sources/papers/morning-specdecoding2024-llma.pdf`。https://arxiv.org/pdf/2304.04487v1
- SpecInfer v4：PDF 第 3–9 頁，§3–§5.1、Table 1、expansion/merge、boost-tuning、Algorithm 2、tree attention、multi-GPU。PDF：`sources/papers/morning-specinfer2024-2305.09781v4.pdf`。https://arxiv.org/pdf/2305.09781v4
- 官方 flash-attention README：2026-11-18 讀取 FA3 beta requirements 與 FA2 CUDA hardware support。https://github.com/Dao-AILab/flash-attention
- vLLM 0.6.3 APC 定義與例子、Implementation 的 block/prefix 關係、engine arguments 的 block-size、swap-space、cpu-offload-gb、GPU memory utilization。本次對正文新補充再次讀取，原版文件版本保留。
  - https://docs.vllm.ai/en/v0.6.3/automatic_prefix_caching/apc.html
  - https://docs.vllm.ai/en/v0.6.3/automatic_prefix_caching/details.html
  - https://docs.vllm.ai/en/v0.6.3/models/engine_args.html

## 圖像實看與採用

正文保留原有 18 個原幀，新增 6 個影片原幀與 6 張論文圖，共 30 張內容圖。
原有 18 幀：320、370、660、765、1150、1205、1217、1265、1295、1390、1440、1480、1550、1625、1700、1715、1785、1800 秒。
已將既有影格資料夾六張 contact sheets 全部看完，對照原課文段落與前後畫面；1480 秒的計數程式畫面另外全尺寸讀取。

新增原幀均全尺寸實看：
- 220：官方 Coding 規則及 TODO 位置。
- 275：一般逐 token 與平行候選評分。
- 400：第二個候選失敗、後續依賴分支失效。
- 500：memory hierarchy、分塊與 fused kernel。
- 1598：FLOPs 與 HBM I/O 兩張曲線。
- 1890：生成程式旁的 nvtop，對照 utilization 與記憶體用量。
位置：`assets/frames/rXfp9Yo5HwU/hw3-deepening/`。

另外抽取的候選 125、590、1055 秒放在相同專屬目錄，未採用到正文。
候選 contact：`.qa/hw3-deepening-20261118/frames.jpg`。

論文的五個完整來源頁與六張裁切圖全部實看：
- FA2 PDF p8 Figure 2 → `flash2-fig2.webp`，1175×640。
- FA2 PDF p9 Figure 3 → `flash2-fig3.webp`，1188×450。
- FA3 PDF p6 Figure 1 → `flash3-pingpong.webp`，1175×293。
- FA3 PDF p6 Figure 2 → `flash3-pipeline.webp`，1175×308。
- LLMA PDF p2 Figure 2 → `llma-fig2.webp`，991×465。
- SpecInfer PDF p8 Figure 4 → `specinfer-fig4.webp`，1171×515。
位置：`assets/slides/hw3-deepening-20261118/`。
FA2 Figure 3 與 FA3 Figure 1 的裁切曾帶到鄰近文字邊緣，已重新從 PDF 擷取並再實看；圖說將 SpecInfer 的「欄是 query」方向明寫，與來源圖一致。

## 可執行補充與實際結果

程式：`experiments/fast_inference_deepening.py`
notebook：`experiments/fast_inference_deepening.ipynb`
結果：`experiments/output/fast-inference-deepening/results.json`

使用 NumPy CPU，無模型下載、訓練或 API 呼叫。Python 程式執行 exit code 0；notebook 11 個 code cells 逐格執行，輸出已存入檔案。

- p=(.4,.35,.25)，q=(.95,.025,.025)：接受率 .45、residual=(0,13/22,9/22)，接受質量與拒絕重抽質量相加逐項回到 p。
- seed 20261118，100,000 次抽樣：比例 (.40240,.34776,.24984)，實際接受率 .45283。
- temperature=2 將 (.8,.2) 轉成 (2/3,1/3)。
- online softmax 兩塊結果為 30；已保留每塊 m、l、u。
- N=3,d=2、非整除分塊：前向與 dense 最大差 2.22e-16；Q/K/V backward 對中央有限差分最大差分別 3.50e-10、2.58e-10、2.72e-10。
- N=5,d=2,M=16 floats：read=110、write=80、total=190；標準 attention total=140。逐塊迴圈與公式一致。
- N=1024,d=64,M=64000 floats：read=796672、write=405504、total=1202176；M=16000 floats 時 total=3610624。
- alpha=.8,gamma=4,c=.1,verify_cost=1.3：期望新增 3.3616、成本 1.7、speed=1.97741176。
- EOS 例保留 [41,99]；前綴例依 token 共同長度算完整 blocks。
- 正規化 Hadamard 後 qR=(4,4,4,4)、kR=(5,-1,-2,0)，內積前後均為 8。
- 教學計時表中位數 .81/.57，speed=1.4210526，新方法 112.2807 tokens/s。
- KV 容量例 112 KiB/token、1.75 MiB/block、256 blocks=448 MiB。

## 已處理的內容關節

- p 為 target、q 為 draft，明寫 Chen 論文使用相反字母。
- greedy 走 argmax；抽樣模式先套 temperature/top-k/top-p，再算接受比與 residual。
- prefix_len=5、gamma=3 的 logits 索引逐格列出。
- retained draft / all drafted 和每次條件接受率的分母分開。
- 每輪輸出可能超過剩餘預算，追加前裁切，遇第一個 EOS 停下。
- I/O 計數保留外層 Tc 與尾塊；floats/bytes/GiB、作業加法估時與實測欄位逐一說明。
- backward 以 D_i=dO_i·O_i 重建全列 softmax 修正項，包含 scaling。
- FA2 split-Q、FA3 128-thread warpgroup、register 壓力與 FP8 rotation 對照原文。
- Theorem 2 / Proposition 3 以原始範圍解讀，未寫成每個固定 M 都有同一個普遍下界。

## 版面與工作範圍

已讀並使用 video-to-illustrated-lesson、c34/im-human、modern-web-guidance。
modern-web-guidance 的 responsive-table / accessibility 兩份指南完整讀取；新增寬表沿用 table-scroll，加 tabindex=0、role=region、具體 aria-label，th 有 scope。新增圖片帶尺寸、alt、判讀圖說及原來源連結，沿用原圖放大方式。

本次只變更本課及專屬教材、assets、實驗、讀源記錄。全站 build、公開頁視覺驗收與 production/catalog 整合交由 root。
