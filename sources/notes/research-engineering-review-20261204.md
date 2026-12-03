# 2026-12-04：課程架構與研究工程補充

## 調整方向

原網站已有 686 篇講義，跨年度的原課內容、算例與實作相當完整。本輪保留既有教材，新增一條把問題定義、實驗設計、訓練及部署決策串起來的閱讀路線。

「研究與工程實戰」包含 9 篇核心課：8 篇新講義加上原有的 `agent-research`。另外安排 14 篇既有講義供延伸閱讀。核心與延伸各自翻頁，讀完核心最後一篇時停在該路線的完成位置。

## 新增教材

| 講義 | 重點 |
| --- | --- |
| research-problem-contract | 決策成本、可行約束、oracle 實驗與成功條件 |
| research-split-stress-tests | 資訊可用時間、時間切分、群組留出與捷徑壓力測試 |
| research-uncertainty-and-selection | 配對比較、重抽樣單位、選模偏差與模型組合 |
| research-path-dependence | 競爭假設、介入實驗、經驗上限與方法探索 |
| research-numerical-stability | 浮點格式、穩定計算、AMP 與梯度診斷 |
| research-roofline-and-serving | 算術強度、KV Cache、延遲與 profiler 判讀 |
| research-calibration-and-routing | 校準、temperature scaling、決策門檻與拒答 |
| research-capstone | 在錯誤成本、人工成本及延遲約束下選擇方案 |

共 42 節、40 題與 5 個互動。新講義使用 `origin: original-extension`，來源欄位保存實際閱讀章節。論文與官方文件連結均已核對。

## 校閱後的修正

- Oracle 實驗固定下游模型，以正確證據替換檢索或 OCR 輸入。結果改善時，優先處理輸入；仍然失敗時，檢查下游推論與輸出要求。
- 固定 32 筆的過擬合測試用來排查訓練鏈。容量判斷另比較全資料的訓練與驗證曲線。
- AMP 的 `GradScaler` 在訓練迴圈外建立。有效樣本或 token 數不同的 microbatch，依各自占有效 batch 的比例加權。
- 中心差分明確指定座標方向或向量方向；成本門檻先用真實條件機率推導，再說明估計機率的部署校準條件。
- 配對互動在沒有不一致樣本時呈現觀測差，省略退化的常態近似區間。時間切分從第 0 日起算，無合法訓練日的情況直接顯示原因。

## 資料與導覽

`data/lessons.js` 保存導覽所需的 metadata；正文、練習與來源移至 `data/lesson-pages/<id>.js`，進入講義時載入。`data/lesson-search.js` 在首次全文搜尋時載入。三者使用 classic scripts，支援直接開啟 `file://`。

核心課目及順序由 `routeGuides.steps` 定義，延伸教材來自 `routeDefs.lessonIds` 扣除核心課。返回主題連結統一使用 `subjectOf()` 的正規主題名稱。筆記與閱讀進度沿用原有儲存方式。

建置程式每 25 篇顯示進度，並重新檢查教材、圖片與來源進度。README、內容 schema 及導覽測試同步更新。

## 驗收結果

| 項目 | 結果 |
| --- | --- |
| 完整 strict build | exit 0；694 篇 ready、28,686 張圖、0 警告 |
| 十條路線 | 固定核心課序、首中末翻頁、核心與延伸邊界、章節重載、續讀與手機導覽全部通過 |
| 研究工程回歸 | 9 篇核心課、5 個互動、數值例子與零差異／無訓練資料邊界全部通過 |
| 離線使用 | file://、首次搜尋載入、原講義、筆記保存、手機寬度通過；JavaScript errors 為空 |
| 語法與差異 | Node、Python 語法檢查及 git diff --check 通過 |

講義索引從 150,184,192 bytes 降到 606,236 bytes，減少 99.60%。全文索引為 45,814,115 bytes，在第一次搜尋時載入。網站重建時間為 `2026-12-03T18:38:17+00:00`。

執行指令：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/build_site.py --strict
.venv/Scripts/python.exe -X utf8 tests/navigation_verify.py
.venv/Scripts/python.exe -X utf8 tests/research_engineering_verify.py
node --check app.js
node --check assets/ui/research-labs.js
```

導航回歸報告與桌面／手機截圖保存在 `.qa/`。
