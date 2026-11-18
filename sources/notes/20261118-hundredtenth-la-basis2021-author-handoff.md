# 110 基底與維度交接

作者已完成，待獨立 peer 與 root 整合。

- 目標：basis-dimension-2016。
- 新增 1 節「把小空間的基底補到大空間」，插在 use-dimension-as-a-counting-bound 後。
- 18 個既有段落追加 21 張原幀，新節使用 4 張，共 25 張。
- 候選：70 節、80 圖、24 互動題＋36 詳解＝60 題；16 張唯一來源卡。
- 保留原 69 節、全部 60 題與 43 格 Notebook；沒有新增學習 Notebook。
- 兩片錄影：CIu6IrmuGk8（2020/10/23）與 miobPHqRlng（2020/10/28），2021–2023 課表沿用。
- 已讀：21 PDF 頁、21 PPT 張、8 notes、115 ASR 段、552 候選幀／19 索引；25 採用原幀全以原尺寸讀取。
- 33 列官方來源、時間與 PDF 頁碼完整映射。

## 交接檔案

- additions：sources/notes/20261118-hundredtenth-la-basis2021-additions.json
- 完整候選：sources/notes/20261118-hundredtenth-la-basis2021-full-candidate.json
- 來源閱讀：sources/notes/20261118-hundredtenth-la-basis2021-source-reading.json
- 舊章比較：sources/notes/20261118-hundredtenth-la-basis2021-source-comparison.json
- 作者 QA：sources/notes/20261118-hundredtenth-la-basis2021-author-qa.json
- 數值與 Notebook 實跑：sources/notes/20261118-hundredtenth-la-basis2021-author-runtime.json
- 原幀與圖說：sources/notes/20261118-hundredtenth-la-basis2021-selected-frames.json
- peer canonical：sources/notes/20261118-hundredtenth-la-basis2021-peer-review.json

## 核算

21 項 exact checks 與 44 條新增 KaTeX strict render 通過。原 Notebook 第 1 格原樣執行，兩份第 23 格只修改 SPACE／CANDIDATE，三格完整執行。直線在 xy 平面內為目標維度 2、候選維度 1、contained=True、generates=False；補 e₂ 後為 2、2、True、True。

## 來源對照

PDF 第 7 頁部分向量字形缺漏，直接重 render 仍相同；影片 1092 秒包含完整式子，已採用。第 14 頁及影片 1698 秒保留 +6／−6 的兩版差異，沿用舊章 rank 4／rank 3 分析。官方 36-5 至 37-1 的部分頁碼與實際主題頁有位移；課表連結保留官方值，course_map 另存 actual_content_pages。7 張新來源卡在本章均是新 ID；catalog 既有 PDF 的期中複習閱讀關係由 root 合併保留。

## root 腳本

由 root 維護 .qa/20261118-hundredtenth-root-integrate.py、.qa/20261118-hundredtenth-root-finalize.py、.qa/20261118-hundredtenth-root-aggregate.py。
作者未執行這三支，未改 formal/shared 檔案。
