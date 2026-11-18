# KV Cache 三篇完整改寫與來源閱讀

日期：2026-11-11
作者：gan_wasserstein
主片：https://www.youtube.com/watch?v=fDQaadKysSA
工作區：C:/Users/hpisj/learn_cs/李弘毅class

## 已保存講義

- content/lessons/kv-cache.json：21 節、18 題、13 張原幀 + 1 張數值圖，正文純文字 9501 字元。
- content/lessons/latent-attention.json：18 節、18 題、7 張原幀 + 1 張數值圖，正文純文字 8336 字元。
- content/lessons/cache-strategies.json：20 節、18 題、8 張原幀 + 1 張數值圖，正文純文字 7889 字元。
- 共 59 節、54 題、28 個不同原片影格、3 張實算圖。正式 JSON 維持 draft，等待獨立全文審閱與 root 的網站整合。
- .qa/kv-series/<lesson-id>-draft.json 與正式檔同步。
- 舊 19 個 section anchors 均保存，kv-cache 互動保留；prerequisites、related、routes、order 等既有欄位沿用正式檔。
- 使用 video-to-illustrated-lesson 與 im-human 教材流程：來源全文、原幀、因果說明、手算、可重跑例子、全文回讀。正文依機制重新組織。

## 主來源完整閱讀

1. sources/transcripts/fDQaadKysSA.zh-TW.json：1124/1124 作者繁中 cues 全讀，第一 cue 3.269 秒、末 cue 至 2313.177 秒。原片完整讀取範圍 00:00–38:33。
2. sources/video/fDQaadKysSA.mp4：1280 × 720 原片。
3. sources/pdf/ml2026-inference.pdf：55 頁教材，本輪完整讀第 29–55 頁文字及圖像，全部 27 頁均以實際圖像檢視。FlashAttention 部分由既有專篇承接。
4. 官方 https://speech.ee.ntu.edu.tw/~hylee/index.php 與 https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php 已閱讀，核對 3/20 推論加速單元（ml2026-spring-t01-r004）、兩支影片、投影片與 HW3 LLM Fast Inference。
5. sources/code/ml2026-flash-lecture.ipynb 全 16 cells 已讀。課堂投影片第 28 頁的 Colab 連結：
   https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing
   該 notebook 著重 FlashAttention。三篇以獨立 NumPy 小模型與張量手算補足 KV 路徑，未改寫 FlashAttention 正文或作業。
6. experiments/inference_and_editing_examples.py 原有內容全文已讀，沿用既有一維 MLA 手算與容量例子的正確數值；未修改該共用程式。

## 原幀

sources/frames/fDQaadKysSA.json 現有 39 個候選：舊 29 個 + 新 10 個。舊候選全以接觸表檢視；正式採用者再逐張檢視。新幀 72、134、245、303、705、880、1138、1700、1858、1992 秒均由保存原片抽取並逐張看過。

- kv-cache：72、134、140、176、215、245、303、410、502、570、1700、1858、1992 秒。
- latent-attention：655、705、748、805、880、927、980 秒。
- cache-strategies：1040、1105、1138、1190、1310、1470、1540、2250 秒。
- 全部原幀 1280 × 720；3 張計算圖分別為 1680 × 644、1680 × 644、1680 × 630。正文 img 均保存實際 width/height。
- 3 張計算圖逐張檢視，標籤、數字及圖說與結果一致。
- 未採用課堂 API 價格表作為現行價格。前綴成本例子明示假設費率。

## 外部原始來源與實際已讀範圍

- sources/papers/kv-deepseek-v2.pdf，arXiv 2405.04434v5：第 4–9 頁全文。MHA/MLA、共同 KV latent、query 壓縮、decoupled RoPE、縮放、Table 1。未把其他 MoE/訓練段落標為已讀。
- sources/papers/kv-gqa.pdf，2305.13245v3：第 1–2 頁全文。GQA 定義、group pooling、uptraining。
- sources/papers/kv-streamingllm.pdf，2309.17453v4：第 3–6 頁全文。sink、Table 1/2、PG19、換行對照、cache-relative position、RoPE/ALiBi。
- sources/papers/kv-scissorhands.pdf，2305.17118v2：第 3–8 頁全文。重要性持續、逐 head 熱圖、低分歷史統計、近期保護、層預算、OPT 評估。
- sources/papers/kv-h2o.pdf，2306.14048v3：第 3–6 頁全文。heavy hitters、累積分數、近期保留與線上選擇。
- sources/papers/kv-prefix-caching.pdf，2601.06007v2：第 2–5 頁全文；第 1 頁核對標題及摘要。正確標題為 Don’t Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks。
- sources/papers/kv-gemma2.pdf，2408.00118：第 2 頁全文及 Table 1。
- sources/papers/kv-mistral7b.pdf，2310.06825：第 2 頁全文。
- 各 PDF 的文字留在同名 .text.json，下載入口留在 sources/notes/kv-series-acquisition-20261111.json。
- sources/code/kv-deepseek-v3-model.py：MLA 類別初始化與 forward 全文（naive/absorb、norm、兩個 cache、scores、value/output）。
- sources/code/kv-deepseek-v3-config.json：全部設定。
- https://developers.openai.com/api/docs/guides/prompt-caching：閱讀前綴重用、儲存端點、命中規則、cached token 用量及計價段落；未宣稱全文。正文採一般原理，費率另設教學值。

## 來源差異的處理

- 原片 Gemma 2 算例在講解中明確暫採一般 MHA；因此右側 32 heads、736 KiB 是當下的教學假設。正文先保留這層條件，再換成實際 16 KV heads、368 KiB，最後按 23 global + 23 local 層算到 2.15625 GiB。
- 原片 API 表頭為 gpt-5.4，字幕口述 GPT-4o；正文未將該表當作現行費率。
- 前綴快取論文 v2 Table 1 的 Gemini System 值為成本 41.4%、TTFT 6.1%，圖與原片使用 52.2%/13.1%。正文採 Table 1 與圖一致的 GPT-4o System 45.9%/30.9%，並交代 10k 系統提示、每條件 40 個獨立工作階段、工作階段內多輪快取。
- Scissorhands 原圖每個面板是一個 query 位置，每列是 head，正文按此解釋。第 6 頁演算法列 I[:-r] 與近期保護註解存在表面不一致，本篇依方法敘述講近期保護；教學程式明確使用自己的規則。
- Mistral 視窗符號與本篇可能採不同計數慣例；正文明定 W 包含自己，最遠距離為 L(W−1)。
- MLA 手算明定三個歷史位置為固定可見集合。完整 decoder 若納入當前位置自己的 K/V，就再接一列 c 與位置 key。位置例子使用三份 c 對應 0、1、2，query 在 3。
- 吸收矩陣後保留原 score scale；含 decoupled RoPE 時是內容 key 維度加位置維度，而不是 latent 維度。
- 官方程式存 kv_norm 後的 c；容量由 cache dtype 計 bytes。權重 FP8 設定未被用來推定 KV dtype。

## 實算與結果

程式：experiments/kv_cache_series_examples.py
輸出：experiments/output/kv-cache-series/results.json
執行：.qa/torch-env/Scripts/python.exe experiments/kv_cache_series_examples.py
最後執行 exit_code 0。未修改全域 build、路線或其他章節。

1. 2D causal attention 手算：o3 = (1.2669563948, 0.7330436052)，o4 = (2.1931757359, 0.8757175549)。
2. 兩層 NumPy decoder，float64、seed 2026、Dmodel8/Hq4/Hkv2/Dhead2，固定 tokens 比對完整重算及 cached 路徑。長度 4/5/6/7 最大 logits 差 0、4.44e−16、2.22e−16、2.22e−16。每層投影位置數 22→7；每 head 每層因果配對數 74→28。這些是固定輸入的運算比較。
3. Prefix：[1,2,3,4,5,6] 與 [1,2,3,4,7,6] 共用前四格，suffix logits 差 0。最後相同 token 的第一層 K/V 差 0，第二層 K 最大差 0.001170578922、V 最大差 0.001918718204。
4. GQA 四 query heads、兩 KV groups，四個 heads 分別計分與輸出；講義列前兩個 head 的可手算結果。
5. 容量：MHA32/GQA8/MQA1 為 4/1/0.125 GiB；每 token128 KiB；6 GiB 四序列各12288 tokens；不同長度按有效量3.5 GiB、padding6 GiB；混合層2.25 GiB；Gemma對應值如上。
6. MLA 兩 heads、三份2D c、兩維 RoPE。兩路相同 logits 與輸出。head1 logits[2,.5,3]、輸出(.9433882678,1.4925676367)；head2 logits[1,−1,−1]、輸出(1.1065069789,.6804790632)。每位置展開12值，吸收4值。
7. MLA 容量：16heads/128維內容 K/V 共2 GiB；latent512為256 MiB，加64位置維度為288 MiB。若展開每head位置key，完整展開為2.5 GiB。
8. ReLU 順序反例 .5 vs0；W3/L4最遠距離8；ring slot t%4。
9. PPL：p=[.5,.25]，NLL1.03972077084，PPL2.82842712475。
10. Retention：3策略×4預算共12組，每組12次線上更新、3組各4次凍結快取 probe。預算指步間保存量；計分時先加入新位置，暫時最多 budget+1，挑選後回到預算。Probe 不加入新KV。B4保留 Recent[9,10,11,12]、Sink[1,10,11,12]、Heavy[1,2,11,12]，三組目標命中分別4/2/1、3/3/0、2/4/0。one-hot readout的L1=2(1−m)逐次相符。
11. 假設輸入費率：4請求固定6k+新1k，28→11.8（57.857%）；首次寫入費率1.25時13.3（52.5%）。與供應商當期價格分開標示。

## 作者回讀與接續

- 59 節正文逐節回讀完成，54 題含所有選項、答案、解析逐題回讀完成。
- 修正 suffix 首次定義、RMSNorm 簡釋、q轉換圖說、固定可見集合、步間預算與暫時計分集合。
- 所有圖實際尺寸與本地來源連結檢視通過；舊anchors和data-lab完整保留。
- 另一位作者待做獨立全文審閱；root 負責 strict build、KaTeX/圖片/手機/互動/路線，並移除舊 sources/production/root-inference-editing-20261110.json 中重複的 fDQaadKysSA 條目。

## 整合更新

2026-11-11：獨立全文同行校閱通過（sources/notes/kv-cache-series-peer-gan-basics-20261111.json），三篇正式與review稿status已設ready。舊重覆production條目已移除；root接續桌機、手機與互動檢查。

三篇桌機1280與手機400px閱讀檢查已通過；公式0錯誤、無整頁水平溢出，所有表格位於閱讀欄內。KV互動的4序列/6GiB原生輸入得到12288tokens/序列。MLA兩組attention權重改為上下兩行，手機可完整顯示。production已標complete，UI紀錄：.qa/phase19-integration-review-20261111.json。
