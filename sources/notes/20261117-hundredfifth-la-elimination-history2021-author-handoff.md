# 第 105 批交接：消去法的歷史故事

承接 `solving-linear-equations-2016`。在 `nine-chapters-grain` 追加原片兩張圖與算籌方向對照；緊接插入「把消去步驟編成方程歌」、「天、地、人、物：未知數也能有名字」兩節。共 8 張原幀，沿用原有 60 題及禾束 Notebook。

## 來源與讀圖

影片 `4amCguKincQ`，2020-09-25 上傳，2021–2023 課表共用。15 段 ASR、8 頁 PDF、8 張 PPT／4 個 notes、71 張候選幀／3 張 contact 已讀完。採用 132、186、270、294、312、330、360、402 秒八張原片畫面；全為 1440 × 1080。

禾束答案為 37/4、17/4、11/4，逐列代回是 39、34、26。新增對照 `3R2−2R1=(0,5,1|24)` 已用 Fraction 核算。四色方程原頁的物品是瓜、梨、桃、榴；正文、表格、圖說均已同步。小說的十九元只按課堂引用介紹命名與變數欄位。

## 可審閱檔案

- `sources/notes/20261117-hundredfifth-la-elimination-history2021-content-draft.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-additions.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-full-candidate.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-source-comparison.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-source-reading.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-figure-manifest.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-author-qa.json`
- `sources/notes/20261117-hundredfifth-la-elimination-history2021-peer-review.json`（87 正在獨立審閱）

作者 QA：15 個新增數式通過 KaTeX；8 張圖皆有原尺寸、替代文字與秒數來源；3 個表格。既有 64 節、47 圖與 60 題完整保留，候選為 66 節、55 圖、60 題。實際正式計數會隨第 103 批合併而重算。

## Root 執行入口

```text
.venv\Scripts\python.exe .qa/20261117-hundredfifth-root-integrate.py
.venv\Scripts\python.exe .qa/20261117-hundredfifth-root-finalize.py
```

整合前讀取 canonical peer 與 `sources/notes/20261117-hundredfifth-la-elimination-history2021-root-content-review.json`。整合器以當下正式章為基底，保留 103 的其他段落追加；三筆課表 PDF URL 已對過 fresh 官方列，無頁碼錨點須恢復。完成手機與桌面圖文、兩條路線、三筆課表、題目回饋與表格鍵盤測試後，使用標準 `.qa/20261117-hundredfifth-la-elimination-history2021-ui-final-payload.json` 收尾。
