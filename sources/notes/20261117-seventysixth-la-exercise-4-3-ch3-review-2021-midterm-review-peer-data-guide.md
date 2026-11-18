# 期中複習：獨立互審資料指南

Lesson: linear-algebra-midterm-review-2021
父 claim: sources/production/20261117-seventysixth-la-exercise-4-3-ch3-review-2021.json
作者 /root/resume54_author；只持有 vwqFMSHkSuc 與 2021 t02 r016、2022/2023 t08 r027。

## 穩定資料

- 核心：experiments/la_midterm_review2021.py（422 行，自含 SymPy 精確計算）
- main：experiments/output/linear-algebra-midterm-review-2021/main/calculations.json
- main 原 process 9a7afa29b8e74b75b44d03b2b2c20e5b；已親讀 completed / actual exit_code=0，has_more=false。觀察 job 87f5081e59b64ef6a3dcd9abbba35272。
- 36 packets／1,967 arrays／13,096 exact values／98 RREF／304 row operations。
- 每個 packet 有 label、arrays（浮點展示值）、exact（有理字串）、shapes（含空基底）、info。
- info.row_reductions 保存每一步 elementary matrix、state、operation、left P；初始與最後 RREF 皆保存。零殘差可獨立代回。
- 參數行列式以 polynomial_coefficients、roots、samples 保存實值；info 放原符號公式。
- 2015 的原 A 未知；reverse_2015 明列自選可逆 mixing，讓具體 A 與相同 RREF 的差別可見。中間矩陣須再做 RREF。
- 2018 inverse 原矩陣 rows 2/3 與 linked inverse 範例相反，兩個 packet 分開。

## 已完整閱讀來源

20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-author-source-checkpoint.json 記錄全部閱讀與程序。主 37 PDF／37 PPT／91 OMML／5 meaningful notes、100 PNG；141 ASR cues 全讀；24 contact sheets、35 native 原幀、34 採用。linked 59 頁與 PPT 全部由作者／root／author53 分工讀完，逐來源記錄可追。

source-selected-assets.json 保存 34 原幀 caption／alt；1518 秒與 1482 題目重複，未採。4092 秒畫面 d 仍未標記，成稿會提供完整反例。

三個連結短片 YnvAIsjYBFg／KnF2KvZa9tU／BVyWqkkEUKA 為 reference-only 未完成，不納入全片完成聲明。

## 作者製作已完成

59節正文、36題全解、24題選擇題已組裝為65節與60圖。26主圖、22預設Notebook輸出、22作者改參輸出均已原尺寸閱讀。穩定資料沿用保存版本；互審以獨立重算及實改控制格進行。

## Notebook 與改參數資料已完成

- Notebook: notebooks/20261117-la-midterm-review2021.ipynb
- 原完整執行 64767981f1694dcb861002bcabf1c8d4 已親讀 actual exit0：49 cells／24 code 全執行／22 PNG，cell errors、stderr 皆空。程序啟動有平台 IPKernelApp TCP/startup 訊息，非 cell stderr。
- 對照 seed97: experiments/output/linear-algebra-midterm-review-2021/notebook-seed97/calculations.json
- 預設各格: 同目錄 editable-controls.json
- 22 控制／60 欄全部實改：第一格沿用 f88c24384f7e49f3a1359eaf4fd38060 成功輸出；該程序在第二格執行前發現測試值與預設重複而 exit1。將第二格 PARAMETERS 改成 -2 後，原 3582960dfeb443e98870fdcf4f4d224c 接續 2–22，actual exit0；第一格未重跑。
- 作者控制: experiments/output/linear-algebra-midterm-review-2021/author-controls/editable-controls.json
- spec: .qa/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-notebook-spec.json（含 author_changes）；index: sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-notebook-controls-index.json。
- 完整run與圖片索引: sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-notebook-run.json；作者控制run: 20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-author-controls.json。
- core/figures 已同步嵌入；main 圖的局部刷新 18c81ef900504a2292ef9180910f7e6f actual0，僅改圖示範圍／標籤／排版，不重建 main。

{
  "main": {
    "packets": 36,
    "arrays": 1967,
    "values": 13096,
    "rref": 98,
    "rowops": 304,
    "path": "experiments/output/linear-algebra-midterm-review-2021/main/calculations.json"
  },
  "seed97": {
    "packets": 36,
    "arrays": 1963,
    "values": 13069,
    "rref": 98,
    "rowops": 302,
    "path": "experiments/output/linear-algebra-midterm-review-2021/notebook-seed97/calculations.json"
  },
  "custom": {
    "packets": 22,
    "arrays": 1043,
    "values": 7723,
    "rref": 52,
    "rowops": 148,
    "path": "experiments/output/linear-algebra-midterm-review-2021/notebook-seed97/editable-controls.json"
  },
  "author_controls": {
    "packets": 22,
    "arrays": 936,
    "values": 4662,
    "rref": 53,
    "rowops": 97,
    "path": "experiments/output/linear-algebra-midterm-review-2021/author-controls/editable-controls.json"
  }
}

## 最後交接

已完成 linear-algebra-midterm-review-2021：59 節正文、36 題全解、24 題選擇題；組裝為65節，34張原幀與26張實算圖共60圖。49格Notebook包含24個已執行程式格與22張輸出；22組控制的60個參數欄已逐一實改。

正式組裝來源：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-lesson.json
預覽：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-draft.html
資料指南：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-peer-data-guide.md
Notebook：notebooks/20261117-la-midterm-review2021.ipynb
作者來源閱讀：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-author-source-review.json
作者QA：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-author-qa.json
原尺寸圖面閱讀：sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-midterm-review-author-native-review.json

四份數據共116 packets、5909 arrays、38550 exact values、301次RREF與851步列運算，保存於data guide所列位置。原整本Notebook與main已實際執行；未重跑資料建構。

最後圖面修正原 d74a90713f214a96bc4d2e6bd3e17dd6 已親讀actual exit0。sum renderer以方形範圍顯示垂直向量與零向量，僅刷新main12/NB25/author-control11與同步內嵌繪圖來源。三張最終圖片均已作者native閱讀。1212秒原幀alt已明寫A=WU⁻¹。

主片是2020錄影、20201103上傳，2021–2023課表重用。所有141段ASR、37頁主PDF/PPT及5組59頁連結教材均有完整閱讀紀錄。三個reference-only連結短片維持未讀，不納入本篇全片完成聲明。

父claim由root維護，沒有子claim。共用catalog/routes/outline/README均未修改。獨立peer由/root/resume54_peer收尾，root接正式整合與瀏覽器驗收。
