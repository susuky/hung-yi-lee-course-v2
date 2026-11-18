# 預訓練與對齊：完整讀源與作者覆核

日期：2026-11-10  
作者：learning_methods  
講義：pretrain-alignment（正式 ready）

## 官方來源與閱讀範圍

- 課程列：ml2025-spring-t01-r007；官方課表 https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php 。
- 原片：https://www.youtube.com/watch?v=Ozos6M1JtIE ，實際媒體 4794.6 秒、1280×720。
- 媒體：sources/video/Ozos6M1JtIE.mp4。
- 作者繁中字幕：sources/transcripts/Ozos6M1JtIE.zh-TW.json；2199 段全部讀完，0–4794.699 秒；SHA d5985702a58c54570c22a274292cc122428425bd1af41f21a0e86ff5b52cacdf。
- 官方 PDF：sources/pdf/ml2025-pretrain.pdf，共62頁；全文文字 sources/text/ml2025-pretrain.json 分1–16、17–32、33–48、49–62頁讀完。文字 SHA 95d753c951992e1b20d3e573e60a5faa475872d2c38968f95dd12028d63a78b0。
- 字幕分段：0–219、220–439、440–659、660–879、880–1099、1100–1319、1320–1539、1540–1759、1760–1979、1980–2198。每組原輸出皆完整讀取並確認 exit0。
- 詳細游標／原 process／每段時間範圍：sources/notes/pretrain-alignment-reading-checkpoint-20261110.json。

## 原幀

scripts/extract_keyframes.py 從完整原片抽63張候選，process b5ba799d304149beaadc6bdfe1713396，exit0，cursor335，輸出已讀完。63張逐張以原尺寸查看；兩張輸出被截斷後，已從原 store 重新顯示完整圖片。聯絡表未作為逐圖查看的替代證據。

正文採40張，秒數：
160, 215, 363, 429, 590, 700, 889, 969, 1107, 1208, 1268, 1335, 1555, 1604, 1738, 1892, 2044, 2274, 2409, 2471, 2565, 2713, 2939, 3024, 3098, 3236, 3345, 3408, 3474, 3628, 3716, 3848, 3928, 4061, 4160, 4275, 4443, 4599, 4655, 4716。

每張候選的判讀、SHA、尺寸與採用章節列在 sources/notes/pretrain-alignment-frame-review-20261110.json。採用幀的放大連結指向本機原圖；圖說另有原片時間碼。另3張計算圖逐張實際查看，root 也已原尺寸覆核通過。

## 原論文範圍

PDF 均在 sources/papers/pretrain-<id>.pdf，文字檔同名 -text.json。以下頁數是實際讀過的範圍：

| arXiv 版本 | 頁數 | 範圍 |
|---|---|---|
| 2409.00096v1 | 1–10 | 指定頁數 |
| 2312.01552v1 | 1–5 | 指定頁數 |
| 2309.14316v3 | 1–15 | 指定頁數 |
| 2405.05904v3 | 1–9 | 指定頁數 |
| 2305.11206v1 | 1–4 | 指定頁數 |
| 2203.15556v1 | 1–8 | 指定頁數 |
| 2402.04833v1 | 1–5 | 指定頁數 |
| 2410.02465v2 | 1–5 | 指定頁數 |
| 2409.14254v1 | 1–10 | 指定頁數 |
| 2403.18058v2 | 3–6、12 | 指定頁數 |
| 2307.09288v2 | 9 | 指定頁數 |
| 2401.10020v1 | 2–4 | 指定頁數 |
| 2401.01967v1 | 1–7 | 指定頁數 |
| 2402.18243v3 | 2–7 | 指定頁數 |
| 2305.16264v1 | 1–5 | 指定頁數 |
| 2406.17557v1 | 1–8 | 指定頁數 |
| 2306.11644v1 | 1–5 | 指定頁數 |
| 2401.16380v1 | 1–4 | 指定頁數 |
| 2409.16295v1 | 1–8 | 全篇 |
| 2305.15717v1 | 1–4 | 指定頁數 |
| 2309.13638v1 | 8–15 | 指定頁數 |
| 2306.01116v1 | 3–6 | 指定頁數 |

另外讀過 COIG v1 第1–8頁作版本對照；其 Yi 表格與課堂 Qwen2-7B 不同，講義採 v2 第3–6／12頁的資料流程與 GPT-4o 評審。

## 影響教學判斷的來源細節

1. Physics 3.1 的 single 是每人一個傳記版本，訓練有多次曝光。Figure3 的單版本9.7%與multi5＋permute96.6%在同一問答設定下比較；課堂圖以0%→96%概括，圖說直接給精確結果。原實驗測姓名→屬性；課堂動畫例的屬性→姓名方向另行說明。
2. Celebrity實驗另加100k多版本人物，保留100k少版本人物；Figure8的4.4→86.8與10→76.3採各自配置，不併到Figure3。
3. COIG v2 AppendixA.1由人工指出語意陷阱，GPT-4改寫到正確；Qwen2-7B表是GPT-4o評審BELLE-Eval，固定epochs時兩資料組token與步數仍不同。
4. NIFT的web切點按word在25%–75%均勻取樣。base adapter加instruct的MT-Bench8.21與OLL60.10同列。只算teacher續文的mask與分母是本篇明定實作。
5. Unlock的rank分類沿aligned輸出共同prefix，與自由greedy分岔分開算。RT移除user問題、保留assistant＋回答，IT/RT均在回答位置計loss。
6. SelfReward先IFT＋EFT種子SFT，再自行生成偏好配對做DPO。三規則解碼參數來自開發集，EOS隨長度增加；本篇固定EOS機率是另外明定的可解算例。
7. FineWeb去重的survivor分布、RefinedWeb圖的灰色／彩色分母與文件→token計量切換均在正文交代。phi-1語料庫存、重複曝光與CodeExercises分開。
8. 語音比較是9任務10指標；計算預算1.33e18為總運算量。SF與ER的100h結果略高960h，表中原數保留。
9. SliCK每題10 greedy＋160 sampled，Unknown依此程序定義。IDK61.8%是回答子集，coverage58.7%；全部題目的三種結果與效益門檻重算。
10. ROT是2023 gpt-3.5-turbo-0613／gpt-4-0613、temperature0、100句與指定shift示例；C4頻率是proxy。DPO logit-lens為中間表徵投影，另用中性A/B算例核對GeLU係數。按原式3，正倍數縮放key保留正激發集合，只改幅度。

## 可重跑數值與獨立覆核

- experiments/pretrain_alignment_examples.py，277行，SHA 0212885aaa217984affab9c62799c395222e3749144af4d51c5a20bea4689b32。
- 執行：.venv/Scripts/python.exe experiments/pretrain_alignment_examples.py。
- 原 process 6ee64ac7907f4a9f860dddcdc5b2bfce，exit0，cursor310，輸出已讀完；未訓練大型模型。
- experiments/output/pretrain-alignment/results.json，1470行，SHA 0a79ecfa7c56eea1c73260b349222255b0a607d8b085555cabf30c3a1b7bc778。九群完整語義結果已讀，23 checks 全過。
- 三圖：assets/experiments/pretrain-alignment/{compute-allocation,eos-length,coverage-accuracy}.png，作者與root均逐張實看。
- math正式peer：sources/notes/math-cross-pretrain-alignment-20261110.md，SHA 6f6ddde21ba0a4bde632cde9f15fba2abbc3dcecca2a7ec3b20cc040ccffd4c2；277行碼／1470行結果全讀，另110項獨立計算全過，未重跑作者模型。
- math獨立證據：.qa/math-pretrain-alignment-independent-review.json。
- root 已讀35節16題全文、277行碼／完整九群23checks／1470行結果並看三圖通過；另實看590/1268/2274/2471/3928/4443/4716七張原幀與指定primary。正式peer：sources/notes/root-pretrain-alignment-peer-20261110.md，SHA d88b987a8991a13d6e0a8caece0fbb2d0f422dfc15fe2b0616d61a71eeea6d54。

## 講義與渲染

草稿 .qa/pretrain-alignment-draft.json，35節16題、40原幀＋3計算圖，保留 stages/prediction/distill/diversity/compute/known/reward 七個原anchors。
通過的最終草稿SHA 66fafdbf7f80a5f2e2173da21b7f02641e8413c734152d7025ea9e3c06f8d7a3；正式化只改status，content/lessons/pretrain-alignment.json SHA 4c8e4c08c576acd31d91bbcbe0acf5a4c068923a3ba457f46ed5060e25e97132。最終122式KaTeX、166本機引用、HTML公式保留全通過，報告 .qa/pretrain-alignment-render-check-20261110.json 以正式檔SHA更新。

素材與來源SHA：sources/notes/pretrain-alignment-artifacts-20261110.json。
來源深連結六處頁碼、正係數條件與正規化單位已逐項修正並由root覆讀。無未完成內容；整片source complete，production與acquisition由root整合共享目錄。
