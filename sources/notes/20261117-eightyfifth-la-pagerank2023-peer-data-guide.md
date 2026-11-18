# 2023 PageRank 補充：獨立互審資料指南

既有完整講義為 `pagerank-homework-2021`，本批擴充 2023 操作來源與官方模板實跑。既有 2021 主程式、完整 Notebook 與已驗算資料保持原檔；本批不用重新 build 它們。

## 已實際完成的程序

| 工作 | 原 process | 實際結果 |
|---|---|---|
| 作者來源完整讀取 checkpoint | 4388111fd9f8486eb13867c31bcae62c | exit 0 |
| 新核心 main | 6f0cbb00707a4dadb3c33fe785df2ce9 | exit 0；15 packets / 119 arrays / 54,583 values / 74 exact arrays |
| 六張主圖 | 69920da608ba453aa10e1e28d347c00d | exit 0；第一張原有字型減號缺字，已局部修正 |
| 第一張圖的減號局部刷新 | de00d42ee5824f688ce120441ce3124d | exit 0；沿用原保存值 |
| 正式 Notebook | 10b3b81b388d4bdeb6906ab13543332d | exit 0；17 cells / 8 code / 6 PNG；48 arrays / 27,372 values |
| 作者六格全部 14 欄變更執行 | d41b31b850a14a0c8169c9f65aef5ce3 | exit 0；52 arrays / 26,810 values；cell error / stderr 皆空 |

執行器外層另有現有 kernel 啟動環境訊息；Notebook 內所有儲存 cell stderr 皆空。所有主數據及兩套官方 300 ID 排名均已完成。正式 NB 嵌入核心、圖碼、原官方 PageRank.py、兩組輸入與參考排名，離開 repo 亦能跑。

## 請沿保存值覆算

- 核心：`experiments/pagerank2023.py`
- 圖：`experiments/pagerank2023_figures.py`
- main：`experiments/output/pagerank2023/main/calculations.json`
- 預設控制：`experiments/output/pagerank2023/notebook/editable-controls.json`
- 作者改參：`experiments/output/pagerank2023/author-controls/editable-controls.json`
- 正式 NB：`notebooks/20261117-pagerank2023.ipynb`
- 參數與作者改值：`.qa/20261117-eightyfifth-la-pagerank2023-notebook-spec.json`
- 實際 NB runner：`.qa/20261117-eightyfifth-la-pagerank2023-notebook-execute.py`（預設正式；加 controls 為作者六格改參）
- 兩份 NB 執行結果及圖索引：`sources/notes/20261117-eightyfifth-la-pagerank2023-notebook-run.json`、`20261117-eightyfifth-la-pagerank2023-author-controls.json`
- 主圖：`experiments/output/pagerank2023/main/figures/manifest.json`

封包 schema `pagerank2023-workflow-v1`，`cases` 每項含 kind / parameters / arrays / exact / shapes / types / info。所有陣列二維；整數與 Fraction 另存 exact 字串，float 另保留原數字。空陣列請依 shapes 還原。

## 各類參考算法

1. notation：incoming[i] 是 j→i，欄出度正規化；零欄均勻填入。以 Fraction 重算 A、S、dA+(1-d)S、(1-m)A+mS、m=1-d，以及誤用 m=d 的比較。
2. program：官方原碼兩條標記間插入 TODO，原 read/build/normalize/print/tolist/json.dump 保留。用 fresh Python child + runpy 及原本兩個 argv 實際執行；每案的 input.json、PageRank.py、my_answer.json、execution_trace.json、stdout.txt 在 packet info 路徑。
3. 填好的 TODO 延用既有均勻懸空頁規則，score 從 1/n 起點做指定步數，保存含第零步的 history，最後 np.argsort(-score,kind="stable")。stub 保留排序初始化零，沒有 score/history；D/STEPS 對 stub 沒有動作。
4. sorting：stable 降冪保留同分 ID 次序，先 stable 升冪再反轉則同分先後也反轉。
5. directory：在各案獨立資料夾實際 mkdir/chdir/is_dir；保存相對路徑與分支條件。沒有呼叫網路 clone。
6. comparison：按解析後數值清單逐位置比較，保留索引、從 1 起算的位置與缺少值。
7. official：2023 原 repo 兩套 300 頁資料，固定 d=.85 / 50 次；全排名、前幾名、分數、history、transition nonzero 索引和值與原官方答案都在 packet。

## 六個控制格

- cell 3 notation：INCOMING / D / INITIAL_WEIGHTS
- cell 5 program：INCOMING / D / STEPS / FILL_TODO
- cell 7 sorting：SCORES
- cell 9 directory：START_LOCATION / USE_ABSOLUTE
- cell 11 comparison：ACTUAL / EXPECTED
- cell 13 official：DATASET / TOP_N

請用正式 source 實改欄位再執行；setup 可改 OUTPUT_MODE / OUTPUT_DIRECTORY 指向 peer 專用資料夾。原作者 main / 全本預設 Notebook 不需重跑。正文與八題全解、四 MC 已完成。新增稿在 sources/notes/20261117-eightyfifth-la-pagerank2023-additions.json；完整候選同prefix-lesson.json，題目同prefix-practice.json／-mc.json。

## 來源範圍

作者已讀13 PDF原頁、15 NB格（6 code）、六個repo檔含600 input rows及600 reference IDs、34 ASR全片；19原幀親讀，採13張。完整證據與原尺寸 job 在 `20261117-eightyfifth-la-pagerank2023-author-source-reading.json`、`-author-source-native.json`。原視頻ID DjRP5DdtzFM；原片 390秒粉字更正 non-negative，d/m應為d=1-m；804秒 [2,0,3,1] 是格式示意，四頁例實算 [1,3,0,2]。930秒角落零加省略符號是部分矩陣列印，排序零是原未填TODO。2021 HW4 Drive404仍保留原來源缺口，2023完成來源不覆寫它。

## 最終作者更新

- 新增12正文＋1練習節、8全解＋4MC、19圖已組裝；完整候選92節／68全解＋28MC／71圖。
- 局部標題刷新原 eb100ce71cb4424982630cf53b6cabb4 actual0；main01、正式/作者cell3沿原數據，embedded已同步。
- README只含作業名稱與Colab入口；兩處正文已修。最終組裝 d13a4a21a9e34f1cb61ea0a1645bb8bc actual0。
- 題目36陣列362值與兩支刊出HTML程式，原4a1f3bb34eb74eed99de5217c1b67f46 actual0。
- KaTeX64式0錯0警告，原338e493a13404039b59517def22ca84a actual0。
- 作者50 native全讀，紀錄見author-source-native／author-computed-native，沒有未解作者項。
