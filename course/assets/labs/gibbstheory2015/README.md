# Gibbs 抽樣：完整圖文講義與可重算實作

這份實作包對應李宏毅 2015 年 5 月 29 日的「A little bit of theory for Gibbs Sampling」。

## 開始閱讀

開啟 lesson.html，可直接閱讀 36 節圖文講義、30 題測驗與 6 題逐步詳解。每張原片圖旁的時間連結會開啟包內錄影；來源區有 11 頁 PDF、PowerPoint 與完整轉錄。

程式入口是 notebooks/20261121-gibbstheory2015.ipynb。Notebook 已附預設輸出，共 32 格、15 格程式與 6 張圖。

## 執行 Notebook

在解壓後的根目錄安裝套件並開啟：

    python -m pip install -r requirements.txt
    python -m jupyter lab notebooks/20261121-gibbstheory2015.ipynb

依序執行全部格子。程式會在目前工作目錄建立 gibbs-notebook-output，存放本次計算、六張圖與 11 條完整軌跡。

也可直接執行程式：

    python assets/labs/gibbstheory2015/gibbs_theory_examples.py --out gibbs-run

要改抽樣長度或 seed，可用：

    python assets/labs/gibbstheory2015/gibbs_theory_examples.py --out gibbs-run-short --steps 3000 --seed-offset 1000

聯合分布和三種 epsilon 可在 Notebook 的參數格修改。包內的示範已實際測過 steps=3000、seed_offset=1000、joint=[[0.25,0.15],[0.1,0.5]]、slow_eps=(0.2,0.04,0.005)，圖表與文字輸出會跟著更新。

## 六組計算如何接上原課

| 組別 | 會算出什麼 |
|---|---|
| 三城市 | 轉移表、平穩分布、逐日分布、原始 notes 計數與新的實際日記 |
| 兩位元 Gibbs | 從 joint 得到條件機率，依新值逐格抽樣，組成完整轉移矩陣 |
| 加總證明 | 四個舊狀態的流量如何按舊變數分組，最後得到目標機率 |
| 更新順序 | 逐格更新、全讀舊值、每格取眾數、隨機選座標的完整比較 |
| 條件例子 | 多個吸收狀態、零支撐、兩格 block、週期與原地停留 |
| 混合速度 | 三種 epsilon 的精確分布速度、閉式 TV 與實際長停留軌跡 |

預設保留三條城市各 10,000 次轉移；兩條一般 Gibbs 與六條慢混合各 10,000 輪，每輪更新兩格，共 190,000 次狀態／座標更新。城市的老師原始計數列為來源對照，新的抽樣另外明列 seed。

## 軌跡檔怎麼讀

assets/labs/gibbstheory2015/results.json 保存輸入、所有精確小算例、中間量、抽樣統計與檔名。

城市的 city-start-0.npz、city-start-1.npz、city-start-2.npz 含：

- uniforms：每次抽樣的均勻亂數。
- samples：每次轉移後的城市 ID；0、1、2 對應 A、B、C。
- initial：初始城市；它不計入 samples。

Gibbs 的 gibbs-start-{0,3}.npz 與 slow-{0,1,2}-start-{0,3}.npz 另含：

- p_one：每輪兩個座標各自取 1 的條件機率。
- intermediate：每輪更新第一格後、第二格後的完整狀態 ID。
- samples：完整一輪的輸出；0、1、2、3 對應 00、01、10、11。

城市用 CDF 的左閉右開區間取樣；位元例用 u < P(1) 時取 1。兩種規則都在程式與逐步表中明列。

## 檔案位置

| 路徑 | 內容 |
|---|---|
| lesson.html | 可離線閱讀的完整圖文講義與解答 |
| notebooks/20261121-gibbstheory2015.ipynb | 已執行的互動實作 |
| assets/labs/gibbstheory2015/ | 程式、結果、11 條軌跡與 6 張圖 |
| assets/frames/legacy-mlds2015-spring-original-l025-1/ | 原錄影關鍵幀 |
| sources/video/legacy-mlds2015-spring-original-l025-1.mp4 | 15:36 原錄影 |
| sources/pdf/gibbstheory2015.pdf | 11 頁官稿 |
| sources/pptx/gibbstheory2015.pptx | 原始 PowerPoint 與講者 notes |
| sources/transcripts/ | OpenAI Audio API gpt-transcribe 全片轉錄 |
| sources/notes/ | 逐段閱讀、來源對照、改參數執行與獨立數值覆核 |

原課全長已逐段讀取；23 張入文原幀與 6 張計算圖已逐張看過。獨立數值覆核從原始條件另寫計算，逐筆重建全部 11 條保存軌跡；報告在 sources/notes/20261121-gibbstheory2015-independent-numerical-peer.json。
