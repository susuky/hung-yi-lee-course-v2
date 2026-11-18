# 2021 HW4 PageRank：獨立互審資料指南

更新：完整講義、60 題全解、24 MC、所有作者原尺寸圖檢查及已執行 Notebook 均已完成；正式作者 handoff 已保存。請沿用以下已保存資料。

## 邊界與來源

- 課表 row：la2021-fall-t12-r006；lesson：pagerank-homework-2021。
- 原 HW4 Drive 影片 1Pgtcq3Ijg16Jb2gG_uNwgFIqqd76eDMA 實際 HTTP 404，該來源 source_read_complete=false、partial。
- 同課觀念補充片 8kH2L5xF8vE 已讀完整 104 段 ASR；另讀 PPT 嵌入英文片的 6 段、口述缺口的 18 段局部轉錄。補充片獨立記 complete，沒有覆蓋作業影片缺口。
- 作業 20 頁 PDF／20 張 PPT、全部 3 筆 substantive notes、官方 15 格 Notebook、repo 的 6 個檔案、概念簡報 19 頁、兩份 13／27 頁參考論文全文均已讀。
- 源資料指南：sources/notes/20261117-sixtyfourth-pagerank2021-source-preparation.json / .md。
- 20 張採用原幀及 6 張作業簡報：sources/notes/20261117-sixtyfourth-pagerank2021-source-selected-assets.json。39 頁 PDF 與 20 原幀均已 native 閱讀。
- 原作業使用 binary links，self loops 保留。輸入每列 i 列出「連到 i 的來源 j」。作業 d=.85、均勻起點、恰好 50 次更新。
- p10 的四頁例子正確排名 [1,3,0,2]；p11 [2,0,3,1] 是格式示意。
- 原 starter 的零出度欄未修補；兩套官方資料皆無零出度。教學程式對可修改的新資料使用 uniform dangling repair。

## 原始實際程序

- 來源 checkpoint：8c1a7ec608504834b7e49ebbb2c220b0，親讀 actual exit 0。
- 核心 main：cb48c9d027f94c74ace05351c1bb8f0c，actual exit 0。
- Notebook 整本：acb2db32def3486db35458dce441e276，actual exit 0；53 cells／26 code／27 PNG，cell error=0、stderr=0。
- CLI：0868cc0c0b394bbc9c13621a28178f22，actual exit 0；兩次真實子程序皆 exit 0，全部 600 個 ID 與官方答案精確相同。
- 主圖初版：0d5e19c4e73646429e9b65b1d18fbece，actual exit 0。
- 圖面 refinement 1：781d7b772bff45f29b251705ce30968b，actual exit 0；16 張沿用資料局部重畫，全部已 native 讀過。
- 圖面 refinement 2：1970531ec2ee4476b8173ceb3ae1f688，actual exit 0；成對長條的標籤採共同高度，局部重畫 7 主圖並實際重執 NB cells 9/11/13/25/27/33/35/51，保留其餘 custom packets。
- 作者 86 欄位修改：原 19f7d6c8b2884cc88010735e301af3e0 已實際完成 controls 1–16（零 error/warning），之後因 control 17 的 TARGET 未改到而在執行前 assertion 失敗。修正 TARGET=2 後沿用前 16 個保存結果，6972e7c6a567494a8c35d71405b19c71 實際只執 controls 17–24；已親讀 actual exit 0。24 controls／86 changed fields 最後 status passed，沒有重跑已完成的前 16 格。
- 早期來源精算：aa8df898da0a445ba5bda0ed9966e38e，actual exit 0；14 精確群組／53 值與 600 個排名 ID。

## 程式與保存資料

- experiments/pagerank2021.py
- experiments/pagerank2021_figures.py
- experiments/pagerank2021_solution.py
- notebooks/20261117-pagerank2021.ipynb
- experiments/output/pagerank-homework-2021/main/calculations.json：31 packets、513 arrays、83,133 numeric values、385 exact arrays（含 6 fresh cases）。
- experiments/output/pagerank-homework-2021/notebook-seed84/calculations.json：31／513／83,133／385。
- experiments/output/pagerank-homework-2021/notebook-seed84/editable-controls.json：24 packets、330 arrays、59,689 values、247 exact arrays。
- experiments/output/pagerank-homework-2021/author-controls/editable-controls.json：24 packets、330 arrays、13,738 values、247 exact arrays。
- 四套合計 1,686 arrays、239,693 numeric values。
- JSON packet 是 {label, arrays, exact, info}；arrays 全部為二維數值列，exact 為同名的 SymPy 表達式字串。大資料不保存 300×300 dense 矩陣，保存 edges、每一步分數與排名。
- Core counts(document) 可讀主資料和 custom 資料。不要以計數代替獨立數值驗算。
- 官方完整輸入／答案：sources/code/la2021-hw4-pagerank/Linear_Algebra_2021_fall_hw4-main/inputs/summary{1,2}.json 及 outputs/answer{1,2}.json。

## Notebook

獨立可執行，setup 格內嵌 CORE_SOURCE、FIGURE_SOURCE、兩套完整官方資料；不需要下載。cell 1 載入、cell 3 跑 seed84 主資料，後面 24 個獨立實驗格。

參數索引：sources/notes/20261117-sixtyfourth-pagerank2021-notebook-controls-index.json
執行報告：sources/notes/20261117-sixtyfourth-pagerank2021-notebook-run.json
已執行文字：sources/notes/20261117-sixtyfourth-pagerank2021-notebook-text.json
圖索引即 run.json images（27 張）：sources/notes/20261117-sixtyfourth-pagerank2021-notebook-images/
作者實際改參：sources/notes/20261117-sixtyfourth-pagerank2021-author-controls.json
改參圖 27 張：sources/notes/20261117-sixtyfourth-pagerank2021-author-control-images/
實際改參程式：.qa/20261117-sixtyfourth-pagerank2021-author-controls.py

| Cell | 實驗 | 可改欄位 |
|---|---|---|
| 5 | incoming | INCOMING, D, INITIAL, STEPS |
| 7 | four_original | INITIAL, STEPS |
| 9 | damping | INCOMING, D, STEPS |
| 11 | orientation | INCOMING, D, STEPS |
| 13 | dangling | INCOMING, D, TELEPORT, STEPS |
| 15 | closed_classes | THETA, D, STEPS |
| 17 | cycle | D, INITIAL, STEPS |
| 19 | contraction | INCOMING, D, LEFT, RIGHT, STEPS |
| 21 | damping_sweep | INCOMING, D_VALUES, TELEPORT |
| 23 | personalized | INCOMING, D, TELEPORT, DANGLING, INITIAL, STEPS |
| 25 | duplicates | INCOMING, D |
| 27 | link_change | INCOMING, SOURCE, TARGET, D |
| 29 | target_search | INCOMING, TARGET_PAGE, TARGET_SCORE, MAX_EDITS, D, STEPS |
| 31 | sparse | INCOMING, D, STEPS |
| 33 | monte_carlo | INCOMING, D, VISITS, BURN, SEED, INITIAL_PAGE |
| 35 | permutation | INCOMING, ORDER, D |
| 37 | sensitivity | INCOMING, SOURCE, TARGET, MIX, D, EPSILON |
| 39 | defective | STRENGTH, INITIAL, STEPS |
| 41 | waiting | D, MAX_FOLLOW |
| 43 | bonus_formula | RANKS |
| 45 | official | DATASET, D, STEPS |
| 47 | ranking_certificate | INCOMING, D, STEPS |
| 49 | indegree | INCOMING, D, STEPS |
| 51 | random_graph | N, EDGE_PROB, SEED, D, STEPS |

同名參數在不同格各自可改，合計 86 欄位。所有 24 作者實驗都修改該格列出的全部欄位後實際 exec 該格原始碼；其中包括 d=1 兩循環、非均勻 p/q、重複邊、換資料集與不同更新步數。

## 完成品與最後修正

73 主節＋6 練習節，共 79 節；60 完整解答、24 MC，52 張講義圖。
正文原稿 .qa/20261117-sixtyfourth-pagerank2021-author-part1.json 至 part4.json；完整組裝 sources/notes/20261117-sixtyfourth-pagerank2021-lesson.json，預覽 sources/notes/20261117-sixtyfourth-pagerank2021-draft.html。
全解 sources/notes/20261117-sixtyfourth-pagerank2021-practice-items.json；MC sources/notes/20261117-sixtyfourth-pagerank2021-mc.json；圖片 sources/notes/20261117-sixtyfourth-pagerank2021-selected-assets.json。
139 張 unique native 已讀完（39 PDF／20 原幀／26 main／27 NB／27 改參圖），另 13 張接觸表。
Notebook 仍為 53 cells／26 code／27 PNG，嵌入程式已同步。暫時 restore 格覆蓋開頭的問題已修，6bf381d2d1344443acad1ee9529cf49f actual 0；fresh kernel setup＋第一個實驗 2.532 秒，cell error／stderr 0。
零步數曲線補 marker，單頁 certificate 以唯一頁面文字呈現；593ef299167e456092ca8c62e4909673 actual 0，數值未重建。
Bonus 改成曲線＋選定名次表；0f5de60290c340158d424aed55590491 actual 0，只實執 NB43，並沿用作者 control20 的既存 packet 重畫；兩張新版已 native 通過。
MC 最終索引為 [2,1,0,2,3,3,1,0,0,2,1,3,1,0,2,2,3,1,0,3,2,0,3,1]，正確選項文字及解析保持。原 9e6d1239d21740819f70950ed188964b actual 0。
練習獨立重算 61 組／255 值：69a79fe47cdb4c519e8f746d9ce96b41 與 3a773c3467aa4e158be7d4da034c61f7，皆 actual 0。
純 Python 程式 experiments/pagerank2021_sparse_solution.py 刊在 Q60，兩套真實 CLI 的 600 個 ID 全部相同；23dc8175d32e48c99d4715bccebbec85 actual 0。
完整交接：sources/notes/20261117-sixtyfourth-pagerank2021-handoff.json / .md。
