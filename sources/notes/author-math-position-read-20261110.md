# 位置編碼與長上下文：全文閱讀、原幀與推導紀錄

日期：2026-11-10  
作者：math_lessons  
來源：Ll-wk8x3G_g  
講義：position-encoding、long-context

## 官方課程脈絡與取得內容

- 官方課綱：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php
- 課程：ml2026-spring，3/27「深入模型內部架構：模型如處理超長輸入」，outline ID：ml2026-spring-t01-r005。
- 影片：https://www.youtube.com/watch?v=Ll-wk8x3G_g
- 頻道標題：如何讓 Transformer 知道輸入 Token 的順序？Absolute、Relative、RoPE、到沒有 Positional Embedding。
- 完整原片：sources/video/Ll-wk8x3G_g.mp4，1920×1080，5383 秒，398238673 bytes，format 616+140。
- 既有公開繁中字幕：sources/transcripts/Ll-wk8x3G_g.zh-TW.json 與 .vtt。取得紀錄 source_type=creator；本輪重用下載，未跑 ASR。
- PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/pos.pdf
- 本機 PDF：sources/pdf/ml2026-pos.pdf，64 頁；全文文字：sources/text/ml2026-pos.json；既有 slides 64 張維持原路徑。
- PDF 全部 64 頁文字已讀。公式、示意圖與動畫中間狀態，以對應的原片關鍵幀逐張補讀。閱讀範圍記為「64 頁文字＋採用圖所需的原片圖像」，未宣稱逐頁全尺寸檢視 64 張 PDF 圖。

## 字幕全文閱讀範圍

2,418 段全部逐段讀完，沒有用關鍵字片段代替全文。

| 段落 | 時間範圍，秒 |
|---|---|
| 1–350 | 0.000–792.191 |
| 351–700 | 792.191–1585.216 |
| 701–1050 | 1585.216–2364.862 |
| 1051–1400 | 2364.862–3171.868 |
| 1401–1750 | 3171.868–3974.904 |
| 1751–2100 | 3974.904–4729.291 |
| 2101–2418 | 4729.291–5382.744 |

最後字幕到 5382.744 秒，對應整支 5383 秒影片。全文涵蓋：self-attention 排列性質、絕對輸入、正弦頻率與合角、相對偏置、ALiBi、T5 buckets、RoPE 建構與內積、頻率用途、Train Short Test Long、PI、NTK-aware、YaRN、Dynamic scaling、LongRoPE、NoPE、DroPE。

## 原片關鍵幀

使用 scripts/extract_keyframes.py，從完整原片抽成 1280×720 WebP。52 張候選全部用原圖逐張檢視，正式講義合計採用 42 張不同原幀：位置編碼 27 張、長上下文 15 張。另有 2 張由數值公式生成的 SVG 補充圖；它們在正文標成補充計算圖，不計入原片幀數。

採用圖及因果圖說如下：

| 秒數 | 講義／段落 | 圖說 |
|---|---|---|
| 225 | position-encoding / order | 看右側的加權加總：每個 value 仍配到原來的權重，所以固定在 D 的 query 得到相同結果。（原片 3:45） |
| 360 | position-encoding / absolute-input | 左、右兩個 A 的內容向量相同；藍框裡相加的位置向量不同，送入 self-attention 的數字也跟著改變。（原片 6:00） |
| 1762 | position-encoding / absolute-input | 圖把四項分成內容、交叉項與位置項。此頁位置項末端的下標應為 n；把 p_m 換成 M_(m−n)p_n 後，左側的 M 也要取轉置。正文已寫成一致的索引與轉置。（原片 29:22） |
| 520 | position-encoding / sinusoidal | 每一對維度共用位置 m 與頻率；sine、cosine 合在一起，才能保留這個角度的兩個座標。（原片 8:40） |
| 700 | position-encoding / sinusoidal | 沿同一列往右看，是同一個維度隨位置的變化。上面的顏色變換密，下面變換疏，對應不同頻率。（原片 11:40） |
| 925 | position-encoding / frequency-clock | 一圈需要 2π 弧度，除以各組每步增加的角度，就得到圖上的三種週期。（原片 15:25） |
| 1000 | position-encoding / frequency-clock | 左圖的高頻組在六個位置內走過很大一段；右圖的低頻組幾乎重疊。圖上的秒針、分針、時針分別對應快、中、慢。（原片 16:40） |
| 1336 | position-encoding / sinusoidal-shift | 把 m 的部分和 r 的部分分開後，原位置的 sine、cosine 成為兩個已知輸入；位移 r 決定它們的混合係數。（原片 22:16） |
| 1435 | position-encoding / sinusoidal-shift | 兩行合角公式整理成一次矩陣乘法；左邊每一個新座標，都由原來兩個座標加權得到。（原片 23:55） |
| 1522 | position-encoding / sinusoidal-shift | 每兩維各自平移，頻率不同就使用不同的小矩陣；其他位置填 0，所以各組不會互相混合。（原片 25:22） |
| 1890 | position-encoding / relative-bias | 圖中的扣分量是 b(m−n)。固定內容分數時，多隔一格就多扣 b；不同內容的 key 還會帶來各自的內容分數。（原片 31:30） |
| 2035 | position-encoding / relative-bias | 橫軸是驗證輸入長度，縱軸是 perplexity，越低越好。相同顏色標示相同訓練長度；例如紫色曲線由 512-token 訓練延伸到更長輸入，展示這個實驗裡距離偏置的外推效果。（原片 33:55） |
| 2130 | position-encoding / relative-buckets | 左邊由一個斜率決定所有距離的扣分；右邊將不同距離區間對應到可訓練參數。（原片 35:30） |
| 2492 | position-encoding / rope | 黑色向量是原來的內容方向，虛線弧是位置帶來的旋轉；向量長度保持原值，方向改變。（原片 41:32） |
| 2649 | position-encoding / rope | 左側每兩維各自旋轉，右側公式依組別給出頻率。本文把第一組編為 i=0，接著是 i=1，直到 d/2−1。（原片 44:09） |
| 3049 | position-encoding / relative-rotation | 原片以 kᵀR((m−n)θ)q 排列；本文寫成 qᵀR((n−m)θ)k。兩式互為同一個純量的轉置，得到相同分數。（原片 50:49） |
| 2847 | position-encoding / relative-rotation | 紅、藍兩條虛線各自多轉相同角度。共同旋轉保留夾角與兩個長度，因此也保留內積。（原片 47:27） |
| 2748 | position-encoding / relative-rotation | 圖中相同的 a 對應固定內容向量、只平移 position IDs 的比較；兩邊增加的 100 格會在角度差裡相消。（原片 45:48） |
| 3418 | position-encoding / oscillation | 固定同一組隨機 q、k，只改相對距離，曲線會上下起伏。縱軸含負值，表示這是 softmax 前的分數。（原片 56:58） |
| 3476 | position-encoding / oscillation | 把 q、k 都設為全 1 後，這段距離內呈現下降趨勢；局部仍反覆回升，對應不同頻率的方向繞回來。（原片 57:56） |
| 3619 | position-encoding / target-lag | 看圖右下：q 在位置 n+2 多轉了兩步，剛好與位置 n 的 k 對齊；相隔一格時仍有角度差。（原片 60:19） |
| 3158 | position-encoding / cache-rotation | 兩邊給出相同純量；左邊每個 token 的旋轉結果能重複使用，右邊的相對旋轉則跟每一對 m、n 走。（原片 52:38） |
| 2405 | position-encoding / cache-rotation | 看圖右側：k 已經帶著位置 n 的旋轉，存入 cache 後可直接與新的旋轉 query 計算內積。V 沿原本路徑保存。（原片 40:05） |
| 5055 | position-encoding / causal-order | 下層的可見前綴不同，先形成不同的中間表示；上層最右邊再讀取它們，順序差異便沿計算路徑傳過來。（原片 84:15） |
| 5100 | position-encoding / training-without-pe | 灰色區域是訓練見過的長度，橫軸再往右才是外推。Copy 任務的 NoPE 紫線維持得較好；Addition、PCFG 等任務的曲線則隨長度下降，讀圖時要連同任務一起看。（原片 85:00） |
| 5280 | position-encoding / training-without-pe | 橫軸是訓練 step，縱軸是 NLL。右圖約 14K step 移除 RoPE，損失先上升，接著在後續訓練中下降；灰線的恢復過程就是 recalibration。（原片 88:00） |
| 3283 | position-encoding / run-the-numbers | 原片程式以 d/2 組頻率決定每對座標的旋轉。上面的短程式先挑一組；完整實驗檔則同時處理整排 token 與多組頻率。（原片 54:43） |
| 3753 | long-context / three-costs | 下排多出的 token 繼續使用 N+1、N+2 等編號時，RoPE 也會繼續累積旋轉角度。（原片 62:33） |
| 3799 | long-context / three-costs | 左圖在 512 tokens 訓練，右圖在 1024 tokens 訓練；橫軸再往右是更長的測試輸入。這組實驗裡，原始 Rotary 曲線隨長度上升，成為後續縮放方法想改善的現象。（原片 63:19） |
| 4265 | long-context / unseen-angle | 左圖的高頻指針已繞過很多圈；右圖的第 32 組只走一段弧。將長度延長時，兩組面對的相位變化很不一樣。（原片 71:05） |
| 3864 | long-context / unseen-angle | 圖中的新方向說明角度範圍如何改變；對低頻組來說，新增那段弧可能佔去很大比例。（原片 64:24） |
| 3960 | long-context / interpolation | 原片把延伸倍數記為 L，本文用 s。最後一個 token 的編號從 LN 縮回 N，每個 token 仍各自保有自己的向量。（原片 66:00） |
| 4017 | long-context / interpolation | 圖下排把相鄰位置間隔從 1 壓成 0.5；模型會面對新的局部角度間隔，課程因此把微調列入這個流程。（原片 66:57） |
| 4150 | long-context / frequency | 每種顏色是向量中的一對維度。同一個 token 在不同配對中，可帶入不同的有效角度。（原片 69:10） |
| 4366 | long-context / ntk-scaling | 把 i=0 代入，指數為 0；把 i=d/2−1 代入，指數為 1。兩個端點就是這個縮放設計的要求。（原片 72:46） |
| 4499 | long-context / ntk-scaling | 圖例列出原模型、scale=4 的前一種方法，以及 α=8 的本方法；三條曲線的設定各自標示在圖例裡。看短序列區域，也能讀到縮放後與原模型的差距。（原片 74:59） |
| 4575 | long-context / yarn-frequency | 原圖橫軸是原頻率，往右越高頻；黃色 YaRN 在高頻保留 1，低頻維持 0.5，中間銜接。此圖是兩倍延伸，下表另用四倍延伸算數字。（原片 76:15） |
| 4698 | long-context / dynamic | 這個規則的重點是每次長度改變，整排 token 使用的倍率也一起更新。（原片 78:18） |
| 4835 | long-context / dynamic | 圖中 dynamic linear 與 dynamic NTK 在短序列區域沿用原規則，進入較長區域後才改縮放。圖的每條線也搭配自己的方法與參數設定。（原片 80:35） |
| 4768 | long-context / position-policy | 左圖的舊位置會隨輸入長度一起移動；右圖使用固定分段函數，位置 4 永遠映成 3.5，新增 token 時沿著右側的半格往前走。（原片 79:28） |
| 4910 | long-context / longrope | 這裡比較的是 Books3 的 next-token perplexity。每條線對應模型與延伸設定；看較長位置時，沿同一條線追蹤其變化。（原片 81:50） |
| 5348 | long-context / drope-long | 橫軸是 distance to needle，代表答案線索離查詢多遠；虛線附近標示訓練長度。圖中分開畫不同檢索設定，藉由把線索放得更遠，觀察正確率曲線如何改變。（原片 89:08） |

未採用候選：1120、1228、1640、2298、2577、2980、4047、4339、5020、5180 秒。1120／1228／2298／2577／2980／4047／4339 與最終採用圖的機制重複，採用較完整的公式或狀態。1640 的展開仍在早期狀態，選用 1762 並於正文校正記號。5020 的 causal 圖未補上中間表示，改採 5055。5180 是切頁空白，不採用。

完整候選清單：
225, 360, 520, 700, 925, 1000, 1120, 1228, 1336, 1435, 1522, 1640, 1762, 1890, 2035, 2130, 2298, 2405, 2492, 2577, 2649, 2748, 2847, 2980, 3049, 3158, 3283, 3418, 3476, 3619, 3753, 3799, 3864, 3960, 4017, 4047, 4150, 4265, 4339, 4366, 4499, 4575, 4698, 4768, 4835, 4910, 5020, 5055, 5100, 5180, 5280, 5348

### 原片細節與正文處理

- 1762：四項展開最後位置項的右端下標應為 p_n；把 p_m=M_(m−n)p_n 代入左側轉置時，必須保留 M_(m−n)ᵀ。正文直接列正確推導，圖說指出這兩個讀圖位置。
- 925／1000：最快、中間、最慢頻率對應秒針、分針、時針；字幕約 983–987 秒有一段口頭順序顛倒，依公式與後續完整圖使用正確次序。
- 2649：全篇頻率索引使用 i=0,…,d/2−1，避免示意圖首組標號與零基底公式混讀。
- 3049：原圖採 kᵀR((m−n)θ)q；本文採 qᵀR((n−m)θ)k，兩者是同一個純量的轉置。
- 3418／3476：單一頻率的內積震盪由 cos 相對角度直接重算。3619 的指定 lag 計算把峰值設在兩格以前。
- 4499：原圖 NTK 綠線標 α=8，PI 藍線為四倍延伸。正文另用同一個 s=4 的例子比較倍率，沒有把原圖兩條線設定寫成相同。
- 4575：原圖是 s=2，橫軸原頻率向右增加；補充圖是 s=4，橫軸組別 i 向右增加而頻率降低，圖說明列兩者設定與軸向。
- 4768：右側固定分段座標為 1,2,3,3.5,4,4.5；正文寫成連續分段函數，與隨目前長度變動整排位置的左圖分別計算。
- 4910：結果圖的指標為 Books3 perplexity。
- 5055：採用已畫出多層中間表示的 causal 圖，對應兩層平均的手算。
- 5348：橫軸為 distance to needle，正文與圖說使用線索到查詢的距離；校準訓練流程保留 14B＋2B tokens 的條件。

## 第一手方法文獻實際閱讀範圍

- Position Interpolation：https://arxiv.org/html/2306.15595v2 ，第 2.1–2.3 與 3.1 節。本文使用 m/s 與半開區間映射，並依原論文的微調設定描述來源。
- YaRN：https://arxiv.org/html/2309.00071v3 ，第 2 節、第 3.1–3.4 節、附錄 A.2 base 推導與 A.3 溫度／消融。正文 ramp 依式 (10)–(13) 的 r=Nθ/(2π)；明確標示採論文 r-ramp，模型實作若用索引或取整邊界需按該定義計算。溫度使用 Q/K 各乘 c，內積乘 c²。
- Round and Round We Go：https://arxiv.org/html/2410.06205v1 ，導言與第 2.1 節 RoPE 公式；本篇指向此研究的頻率分析，未聲稱全文閱讀。
- NoPE：https://arxiv.org/html/2305.19466v2 ，摘要、導言、第 3 節任務／模型與第 4 節結果。正文保留合成任務、各任務訓練模型的脈絡。
- DroPE：https://arxiv.org/html/2512.12167v1 ，導言、第 2 節、第 5–5.1 節；原訓練長度的校準程序與遠距檢索圖一併對照課程。
- LongRoPE：https://arxiv.org/html/2402.13753v1 ，摘要、導言、第 2 節、完整第 3.1–3.3 節及第 4.1–4.2 節方法／評估脈絡。式 (3) 的 prefix retention 保留原樣；LLaMA2 先 128k 400 步、再 256k 600 步、接著 secondary search 至 2048k 的流程已核對。
- NTK-aware 的端點推導同時對照課程與 YaRN 附錄 A.2；正文的 d>2、零基底組別與 d/(d−2) 指數已核對。

## 具體計算與可執行檔

experiments/math_position_encoding.py 共 334 行，輸出 experiments/output/math-position-encoding/results.json，共 13 組計算，實跑 exit 0。root 已逐行讀完程式與 525 行結果並交叉核對：

1. 完整 attention 的 permutation equivariance。
2. [sin,cos] 的平移矩陣符號、d=8 頻率、d=128 三組週期。
3. 絕對輸入四項展開，同距離整體平移後 score 2→0。
4. ALiBi 1:2:4 權重與內容分數改變後的權重。
5. RoPE 二維旋轉、向量長度、相對位移與 −1.830127 手算。
6. 單一頻率的非單調內積與 lag=2 的峰值。
7. 新增候選改變 softmax 分母。
8. causal NoPE 兩層平均、相同輸入與 BOS 指示值。
9. PI 與 NTK-aware 四組頻率，base=63496.0420787。
10. YaRN 論文 r-ramp、振幅 c、logit 倍率 c² 與溫度。
11. 單旋轉平面的動態 PI 舊角度／新角度比較。
12. 兩層小模型的 stale、rerotate 與固定政策 cache 對照。
13. KV cache bytes 與 needle/distractor 分母。

兩層 cache 使用殘差 attention、單位投影、無 LayerNorm／MLP；比較目標是「整段使用目前頻率重算」的輸出。第一層重轉後誤差約 8.88e−16，第二層因 raw K/V 沿用舊 hidden state 而剩約 0.000601121；固定政策 prefill/decode 對齊約 1.78e−15。正文保留這些設定。

補充圖 assets/diagrams/position-rope-scores.svg 與 assets/diagrams/long-context-frequency-scaling.svg 已以相同公式產生 PNG 預覽並逐張 native 檢視，曲線、數字、座標方向與圖例均吻合。

## 正文、練習與交叉校閱

- position-encoding：16 節、10 題、27 原片圖＋1 補充圖。root 全文通過；矩陣投影統一為每列一個輸出的 W，batch 寫成 XWᵀ，並移除自連結。
- long-context：15 節、10 題、15 原片圖＋1 補充圖。root 全文與 13 組實驗對照通過，無新增修改項。
- 兩篇所有選擇題正解位置已分散；答案與解析逐題核對。
- KaTeX 實際渲染：位置編碼 292 式，長上下文 237 式；HTML 解析前後數學內容一致，所有本機圖、內文參照、來源 PDF 與 related/prerequisites 存在。
- 報告：sources/notes/author-math-position-encoding-render-check.json、sources/notes/author-math-long-context-render-check.json。
- 共用網站 UI 與路由由 root 整合驗收。
