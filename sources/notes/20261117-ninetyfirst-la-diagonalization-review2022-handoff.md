# 第91批作者交接：參數矩陣與對角化

作者稿與獨立peer皆完成。主講義 diagonalization-2016 保留原70節、36題完整解答、24題選擇題，加入14個主段落、12題完整解答與8題選擇題。完整candidate為86節、71圖、80題。

## 教材內容

只擴寫2022複習片的新參數矩陣 A(c)。從第二欄展開特徵多項式，推導 u、v、w(c)、P、D、P逆與 detP=3−c。c=2與c=3都列出完整RREF及核空間；補上三步座標、體積、接近3時的分量抵消，以及c=3短鏈與矩陣冪。其餘錄影段落逐一映射到已有完整講義；來源閱讀記錄內有12列對照表。

相鄰來源頁年份標2021與2011，正文稱「參數矩陣題」。本篇使用χ=det(tI−A)，並寫明與原片det(A−tI)的符號對應。

## 可整合檔案

- additions：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-additions.json
- 完整candidate：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-lesson.json
- 完整預覽：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-draft.html
- 新增原稿：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-raw.html
- 原段落追加：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-separate-existing-patches.json
- Notebook：notebooks/20261117-diagonalization-review2022.ipynb

14個主段落插在 cancel-neighboring-inverses 前；兩個練習段落附在最後。separate_existing_patches 的4項主講義append已入完整candidate；另2項分別追加到 linear-operator-diagonalization-2016 的 assemble-the-first-eigenbasis，以及 linear-function-coordinate-2016 的 rescale-the-basis。每項只加入一次。

## 實跑與閱讀

主計算28 packets／352 arrays／2387 values；練習12 packets／63 arrays／402 values，29項數學檢查通過。正文刊出的程式從HTML取出後實跑，exit0。

Notebook有24cells、12code cells、8個可改實驗與15個欄位。default與changed兩份全部實跑，15欄全部換值；每份8個PNG均逐張原生閱讀，所有文字輸出已讀。作者原生閱讀共12來源幀、9主圖、16Notebook圖。第三組由獨立peer改參數實跑。

已修正MC1集合題幹、22處長公式分行、三維圖例重疊，以及可改輸入造成的3項圖中文字錯配。現有公式與數字全部保留；Notebook外部與內嵌製圖程式同步更新。獨立peer在第三組原參數再次實跑後確認修正通過。

## 來源與審查記錄

- 來源：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-author-source-reading.json
- 原生圖像：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-author-native-reading.json
- 作者QA：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-author-qa.json
- 獨立peer：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-peer-review.json
- Notebook執行：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-notebook-run.json
- 精確練習：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-practice-numerics.json
- 刊出程式：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-published-code-run.json
- Modern Web Guidance：sources/notes/20261117-ninetyfirst-la-diagonalization-review2022-modern-web-guidance.json

根端接續正式合併與瀏覽器驗收。
