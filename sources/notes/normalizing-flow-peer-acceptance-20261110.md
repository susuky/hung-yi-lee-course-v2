# Normalizing Flow 交叉覆核接收紀錄

日期：2026-11-10
講義：content/lessons/normalizing-flow.json
正式 SHA256：d5cb53a7783e7e701c3306e86ba033af04bcc812dbd921c49388caa6b19f8850
正文與題目來自已審初稿 ee81d590333eac745d0ee01aa74a60d081e0aaa5549f2e953cc1a09bc7a25f75；正式版僅將 status 改成 ready。

## root 完整正文覆核

root 已完整閱讀 27 節與 12 題，回報 PASS。
涵蓋兩種映射方向、Jacobian 對應點、機率質量／密度、尺度 MLE、兩層 coupling 與 inverse 順序、Glow H×W 倍數、dequantization 與離散機率下界、小訓練及答案解析。
原教材多層索引與 3742 秒圖內 Jacobian 分母筆誤的註解均核對通過。

## root 實際圖像覆核

三張實算圖均原尺寸查看並 PASS：
- density-area：兩邊同座標，左面積4/密度1/4，右面積8/密度1/8。
- scale-mle：標明 encoding z=ax，最佳 a=1/√2.5，體積項符號正確。
- tiny-flow-training：held-out／encoding／generation／NLL 四格位置與 2.619053→2.135185、oracle2.130660 相符。

root 另原尺寸抽查原片關鍵幀 2583／3175／3742 秒，分別核對層次合成、三角 Jacobian 與 J=W 圖中誤植。
其餘採用原幀由作者逐張核對；作者的 25 幀完整觀察見 sources/notes/normalizing-flow-frame-review-20261110.json。

## math_lessons 數值覆核

紀錄 sources/notes/math-cross-normalizing-flow-numerics-20261110.md。
SHA256 d86195091e249daaa576fee03a040b458313dcd7bae5a4c516b0c1b965833d62。
完整閱讀現行 377 行實驗程式、1,144 行結果與 43 checks，三張實算圖亦逐圖查看，PASS。
實跑程式與最後統一 area 圖軸的版本 SHA 都已分別記錄；數值未重跑、未改寫實跑 provenance。

## 正式渲染與引用

.qa/normalizing-flow-render-check-20261110.json 已以正式路徑與 SHA 更新：
364 式由 vendored KaTeX 全數渲染、HTML 公式完整保留、97 引用存在、28 圖皆有 alt、0 issues、0 draft dependencies。
正式版本 27 節、12 題、25 原幀與3張實算圖，狀態 ready。
