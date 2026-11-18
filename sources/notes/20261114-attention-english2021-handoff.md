# 20261114 英文 Self-attention：整合交接

## 成品

主稿：sources/notes/20261114-attention-english2021-additions.json

- attention-basics：新增 4 節、9 題。
- attention-applications：新增 2 節、5 題。
- 合計 6 節、14 題、8 張正文原片幀。
- 兩片英文原課來源全讀：0djMUi2-uV4（746 段作者字幕）、zeCDPYZli0k（1167 段作者字幕），合計約 74 分鐘。
- 原片候選幀 13＋16＝29 張，全部原尺寸實看；4 張空白／未完成／重複幀不採用。
- 官方共用 self_v7 PDF 43 頁已全讀，原課其餘主題與現有兩篇講義逐段對照。

## 插入位置

| 既有講義 | 新 section ID | insert_after |
| --- | --- | --- |
| attention-basics | length-parameters-en2021 | projection-matrix |
| attention-basics | directed-read-en2021 | matrix-output |
| attention-basics | weighting-alternatives-en2021 | values |
| attention-basics | normalization-probes-en2021 | weighting-alternatives-en2021 |
| attention-applications | pooling-counts-en2021 | output-shapes |
| attention-applications | directed-graph-en2021 | graph |

每篇的 sources 與 exercises 一起合併。正文已有兩個已執行 Notebook 下載連結，sources 中也包含程式與 Notebook。

## 可重跑附件

- experiments/20261114-attention-english-examples.py
- experiments/20261114-attention-english.ipynb
- experiments/output/20261114-attention-english/results.json

Notebook 自帶函式，只用 Python 標準函式庫；7 個 code cells 已依序實際執行並保存輸出，6 組例子均可修改輸入。包含長度與成本、讀取方向、權重函數、相同元素數量、整組／單項複製，以及有向圖。

數值例子的重要結果：

- 固定投影維度時參數 40；n=4／8 的四步驟乘法總數為 240／640。
- 不對稱讀取分數 [[0,2],[1,0]]，輸出約 18.807971／12.689414。
- 三種權重函數原始輸出約 2.433111／4／2；全分數加 3 後約 2.433111／26／2.6。
- 全部元素為 3 時，平均都是 3；n=2／4／8 的加總為 6／12／24。
- 整組 [1,3] 複製後平均維持 2.878324；只多放 3 時約 2.956097。
- 有向鏈含自連，輸出 [2,3,6]；反轉邊並重新正規化後為 [3,6,8]。

## 審查

- 全部 53 個新增公式經專案 KaTeX 實際渲染，0 錯誤。
- foundations_2016 已獨立審查 6 節、14 題、全部 8 張正文原幀與完整算例程式。
- ReLU 原片提及時間已依字幕修正為 28:17，連結 t=1697s。
- Notebook 的全部 Markdown、7 個 code cells 與輸出已由 foundations_2016 追加覆核，通過。

紀錄：

- sources/notes/20261114-attention-english2021-reading.md
- sources/notes/20261114-attention-english2021-author-qa.md
- sources/notes/20261114-attention-english-peer-review-foundations.md
- sources/production/20261114-author-attention-english2021.json

Production 維持兩片 in_progress、reviewed=false，content_peer_review.passed=true。剩餘正式合併與 UI 由 root 統一處理。

## 反向互審

SVM 與 Structured 2016 共 41 節、50 題、完整程式及結果已審完；來源措辭與數學修正均確認落盤。

- sources/notes/20261114-svm2016-peer-review-english.md
- sources/notes/20261114-structured2016-peer-review-english.md

SVM Notebook 三步迴圈已改為 step<3 時更新；作者重跑全部11個 code cells，結束變數 w=0.532。修正版程式與保存輸出已讀回確認。
