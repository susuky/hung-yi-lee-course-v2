# 最小平方 PM2.5 作業講義閱讀與製作紀錄

更新：2026-11-10

## 成品

- `content/lessons/least-squares-workshop.json`：ready，18 節、19 張原片幀、1 張實跑曲線、10 題。
- 前置：`orthogonal-projection`。
- 官方影片：8THgU_QI9ko，42:07。
- 官方課表項：la2021-fall-t12-r007，由 catalog 分片管理；本作者 production 只管理影片。
- 完整程式：`experiments/least_squares_workshop.py`。
- 輸出目錄：`experiments/output/least-squares-workshop/`，含 results.json、sweep.csv、mse-curve.png、weights.npy、test_4.csv、prediction_4.csv。

## 完整閱讀範圍

1. 原影片完整 84 段本機 ASR，分 1–28、29–56、57–84 三段通讀。聲音由約 01:21 開始，技術與作業內容至約 41:49，之後道謝與收尾。
2. `sources/notes/la2021-hw5-asr-review.json` 保存 catalog 的全 84 段覆核、41:35–42:07 五段重讀、片頭與片尾靜音檢測。前 81.75 秒與 2513.39 秒至片尾為靜音；已補足全片範圍。
3. `sources/notebooks/la2021-hw5.ipynb`：7 個 cell 全部讀完。
4. 原 repository：README.md 6 行、lg.py 211 行、main.py 148 行，全文。
5. 官方 notebook 使用的 server.1.py 76 行與 server.2.py 78 行，全文。原始入口、資料與腳本來源列於 `sources/notes/la2021-hw5-source-read.json`。
6. NumPy 官方 numpy.linalg.lstsq API 的參數、回傳值及說明全部讀完，核對最小平方、最小範數解、rank、奇異值、rcond 與 residuals 空陣列條件。
7. 已完整閱讀前置正交投影講義，手算例與 bias 位置接續到實作。

Google Slides 原 export 入口回傳 410；正文使用取得的原影片關鍵幀，未宣稱已讀該 Slides PDF。

## 原片圖檢視

原片由 root 下載，依每分鐘加尾段擷取 42 個候選幀。五張 contact sheet 的 42 幀全部檢視，再由作者、root 與 catalog 逐張開啟選用原圖，核對公式、資料表、驗證流程與操作結果。

正文選用秒數：1200, 1740, 1140, 1620, 480, 600, 960, 360, 780, 1320, 1380, 1500, 1800, 1860, 2280, 2100, 2340, 2400, 2040。

- 1200：N=3 的紅色 18 測項時間窗、藍色下一小時 PM2.5 目標。
- 1140：課堂 CSV 示例的日期是 2019；正文實測資料為 2017 古亭站，圖說已區分。
- 1620：Implementation 純文字步驟頁，圖說描述 flatten、concatenate、projection 與預測乘法。初稿誤稱紅色窗已修正。
- 1680 與 1620 為相同頁，已移除重複的 1680。
- 480 / 600 / 960：誤差向量、欄空間投影、常數欄與多特徵權重。
- 360 / 780：垂直回歸誤差、手寫矩陣；原圖 bias 最左與 reader 最後的排列差異已明說。
- 1320 / 1380 / 1500：各 N 訓練不同權重、validation 比較、train/validation/test 用途。
- 1740 / 1800：三個 lg.py TODO、main.py 選 N。
- 1860 / 2280 / 2100 / 2040：取得對應 N 的 test、CSV 實際欄位、取得 repository、填 N 與 MSE。
- 2340 / 2400：未填 MSE 的 999 曲線、未填 predict 的空 CSV。正文已按示範當時狀態解釋。

每張正文圖都有概念圖說、時間回看連結與可放大的原圖。實跑曲線另使用 Matplotlib，與原片幀分開計數。

## 資料與計算

沿用原資料 2017 古亭站：每月 1–20 日 train，21–22 日 validation，23 日至月底 test。18 測項，PM2.5 index 9；time-major 展平，bias 放最後。每月獨立切窗再合併。

N=4：
- train：5712 × 73。
- validation：528 × 73。
- test：481 × 73，使用官方 server 的 stride=N+1=5。
- 原 lg.py 的 train/validation reader 與本篇 X/y 逐值相同；test 特徵也與官方產生及 reader 結果逐值相同。
- 首訓練窗 PM2.5=[15,13,12,10] → 13；末窗 [13,10,15,6] → 7。

完整 N=1–30 sweep 已執行一次，process `d0e3fe8cb0444593a10083db9a67e4a0` completed / exit 0、輸出已全讀。使用 `.venv/Scripts/python.exe`，NumPy 2.5.4、Matplotlib 3.11.2，OPENBLAS/MKL/OMP threads=2。

- 原作業驗證最小值：N=4，train MSE 15.942013896239553，validation MSE 13.808290084501115。
- 全 30 組 X 皆 full column rank；N=4 為 73/73。
- 固定每月第 30–47 小時，共 216 個驗證目標時刻，最小值同為 N=4，MSE 15.241261818684904。
- test 只在 N 選完之後讀取、評估；MSE 18.707042143407623，RMSE 4.325163828504953。
- 同一批 test 的上一小時 persistence baseline MSE 22.18087318087318。
- 481 列 prediction 已用官方 server.2.py 評分，MSE 完全相同；id 0–480 與列序全部保持。

catalog 的獨立結果覆核在 `sources/notes/la2021-hw5-results-review.json`，包含官方 grader、共同驗證時刻逐筆比對與手算。

## 公式與小例檢查

三筆獨立時間窗 x=[1,2,3]、y=[2,2,4]，w=[1,2/3]，殘差 [1/3,−2/3,1/3]，MSE=2/9；Xᵀr≈0。正文已手算 normal equations、預測、SSE/MSE/RMSE，並給出 (n,) 與 (n,1) broadcasting 的錯配例。

UI 校閱發現原 fit 的殘差夾角檢查會拒絕近乎精確擬合。現改用資料尺度的 normal-equation residual 作 gate：
norm(Xᵀr) / [norm(X) × (norm(X)norm(w)+norm(y))]。
原 relative_orthogonality 保留作診斷。精確線性例 MSE=2.6295e−31，新 gate=2.7161e−17 通過；三筆非精確手算與全零矩陣亦通過。檢查在 `sources/notes/la2021-hw5-fit-check.json`，沒有重跑 sweep。UI 另獨立覆核相同小例。

正文講解 N 增加時，同時改變特徵數與目標樣本；固定 y、擴大欄空間的投影結論與本次實測曲線已分清。測試列順序、原 CSV 的 DAY 實為小時、MSE 與 RMSE、原 TODO 999 與空預測皆按實際程式核對。

## 交付檢查

`sources/notes/author-least-squares-validation.json`：JSON 可解析、18 個 section ID 唯一、所有本機圖片與附件存在、前置與相關講義 ID 有效、10 題答案索引有效，errors=[]。

root、catalog 已完成全 18 節、10 題與原幀的交叉校閱，公式、資料形狀、數值與答案均通過。最後修正 1320 的 N 對應欄數、hand_example 的呼叫敘述，以及 2100 的 git clone 圖說。獨立全文覆核紀錄在 `sources/notes/la2021-hw5-lesson-review.json`。正文最終 SHA-256：`e796f999868692a48e7f656b9325169e5a96d8400ee0690e72ddbd2e82344ed3`。桌面與 390px 網站驗收由 progress_ui 整合。

本作者本輪七篇合計 89 節、151 張原片幀、1 張實跑曲線、52 題；10 支完整讀完的原影片。BatchNorm 首尾另以 31 + 13 段音訊補讀，已更新原 production。

七篇製作狀態與來源描述另核對於 `sources/notes/author-seven-lessons-final.json`：七篇均 ready，10 支影片均 complete / reviewed，remaining 為空，來源閱讀欄沒有待補或製作中的舊敘述。
