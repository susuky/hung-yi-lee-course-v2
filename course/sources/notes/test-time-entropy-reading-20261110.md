# Test-time entropy：來源與覆核（2026-11-10）

## 完整閱讀

- 原片 s06mSAGN4gM，來源 https://www.youtube.com/watch?v=s06mSAGN4gM ，長 3824 秒，1280×720。
- 創作者繁中字幕 sources/transcripts/s06mSAGN4gM.zh-TW.json，全部 1713 段、1.334–3822.618 秒；SHA256 8434364a19350a075f1c6cc1dfe2dfc7eca45d460f596652ae8e680724009943。
- 官方 PDF sources/pdf/ml2026-self-improving.pdf，62 頁文字全部讀完；抽取文字 SHA256 a8b15cc33070c529b4ed857735f3c4835e7714066e836789405796a570a65af6。原尺寸另看 PDF 37–42 頁。
- 本篇使用約 27:00–44:55 的信心訊號、TTT、AR entropy 與 Whisper 結果。上集其餘內容由 self-improving-training 擴寫中；影片整體 authoring 維持 partial。
- 原論文 sources/papers/self-improving-2605.08186v1.pdf，11 頁全部文字讀完，SHA256 e40d012ca48852bd4e349adad295837c9f22d8c873dbf4bfc6d0388ee9b23ea9。對照 §3–5、Appendix、所有表格；第 7 頁及 Figure 2 另原尺寸查看。
- 官方程式 https://github.com/CheeEn-Yu/TTA-autoregressiveASR 已定位，但取讀未成功；不列入已讀程式證據。

## 原圖與修正

採用原片九幀：1678、1808、2080、2285、2370、2445、2545、2620、2680 秒，全部以原尺寸逐張檢視。PNG/SVG 兩張數值圖與 Figure 2 原 PDF 區域擷取均已檢視。
- 2545/2620 秒原式少了 log，正文與圖說就近寫出 E[h ∇logπ]，並從乘法法則推導。
- 2680 秒 EM-tok-b 的 b 依原論文 §4.2 定義為 beam search；與 EM-tok 比較的是候選生成。兩個梯度項的消融另用原論文 Figure 2。
- 明列每序列 H 與固定長度 H/T；變長情況稱為抽樣後 token-normalized surrogate，列出三種不同加權量。
- CTC 逐影格路徑與合併文字分布均實算。
- 兩張計算圖第一張 legend 曾遮標題，已移到空白區；只重新繪圖，結果 JSON 未變。

## 程式與結果

- experiments/test_time_entropy_examples.py：236 行，現行 SHA256 93271c1e0fb7248e1d079df2fadf1a1c7b5b81553baf2e0fa9477b7d402d06cc。
- experiments/output/test-time-entropy/results.json：860 行完整讀完，SHA256 86ea9a5c905720e90e29ef0106edd8ad03c305295adcbc1d4e9eb8fdd40876b2。
- 原 process 71dda69f0bc940c1afd5f06347c01df6，exit 0、cursor 499，輸出已讀完，35 checks passed。
- 圖例修正重新繪圖 process 7ebd357a44e94253b23bae45da97cc66，exit 0、cursor 49。
- 最終正式講義 content/lessons/test-time-entropy.json：20 節、12 題、12 圖；SHA256 59b35b31ff052f3933c2d6fb4a62e573df687d22730e1f10d509c29e13c51844。
- .qa/test-time-entropy-render-check-20261110.json 對正式檔：163 公式、47 引用、HTML 保存、vendored KaTeX 皆通過。

## 交叉覆核

- root：sources/notes/root-test-time-entropy-peer-20261110.md，SHA256 dd4f0a00ec85ba16fcc8f03c7295aa843821f39356f14b41ccc2676bbe9e7976。全文 20 節／12 題、236 行 helper／860 行結果、兩張實算圖、原幀 2545／2680、原論文 Figure 2 與 §3–5，以及最後 sigmoid/前置/原幀數修訂均通過。
- math_lessons：sources/notes/math-cross-test-time-entropy-20261110.md，SHA256 228527ee0818185adc73489609d01a65dc43ebd020777c65341c27e83fa38e11。236 行碼／860 行結果、原論文 2–7 與 11 頁、獨立 133 項重算全部通過；證據 .qa/math-entropy-independent-review.json。

## 可重跑

```
.qa/torch-env/Scripts/python.exe experiments/test_time_entropy_examples.py
.venv/Scripts/python.exe .qa/validate-self-improving-render.py content/lessons/test-time-entropy.json
```

新的初始分布可依講義 run-the-example 節從函式 import 測試。前置是 soft target / entropy、反向傳播與 teacher forcing；來源狀態依上集兩篇共同覆蓋範圍整合。
