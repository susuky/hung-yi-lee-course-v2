# 自監督 TA：恢復版實算、22 圖與 Notebook 交接

作者範圍已完成。所有檔案直接保存在 Windows 專案；正文、原片圖與網站整合由本批其他作者接續。

## 交付

- 主程式：experiments/self_supervised_ta2020.py
- 製圖程式：experiments/self_supervised_ta2020_figures.py
- 主結果：experiments/output/self-supervised-ta-2020/results.json
- 圖表清單：assets/experiments/self-supervised-ta-2020/manifest.json
- Notebook：notebooks/20261116-self-supervised-ta-2020.ipynb
- 原尺寸閱讀：sources/notes/20261116-thirtyeighth-self-supervised-ta-2020-recovery-native-review.json
- 作者 QA：sources/notes/20261116-thirtyeighth-self-supervised-ta-2020-recovery-author-qa.json

22 張正文計算圖、Notebook 的 43 格內容與全部文字輸出、18 張 PNG 均已逐項讀完。Notebook 實際執行 21 個 code cells，零錯誤，耗時 47.113 秒。

## 實際運算

seed38 與 seed73 各有 random / collapsed 兩模型，每模型 332 個參數、300 次 SGD、301 個完整狀態。四模型合計 1,200 次更新與 1,204 個狀態。兩份核心資料各 12 NPZ、168 陣列、510,380 值；額外的 Notebook 16 陣列及製圖衍生值另存。

Root 的主與 Notebook 獨立數值報告均 passed，各 216 組、511,538 個比較值，完整重算保存的前向／梯度與全部 SGD 更新。源文報告也已另存 canonical 路徑。製圖與顯示刷新使用保存陣列，新增訓練為 0。

## 讀圖與實作要點

- 主 seed38 collapsed 第 8 至第 9 步 loss 從 .62838765 升至 1.40756386，曲線保留。
- Notebook seed73 random 首步 loss 從 .41334601 升至 .80214635；兩條路徑最終 loss 分別為 .1816877183 與 .1817043604。
- 嚴格正增量與大於 1e-12 的增量分別列印，浮點微增有實際數值依據。
- 圖14使用另存的 L形與十字例子；toy-data 的對角圖屬 180 度對稱，兩者來源已分清。
- 改 SEED 會一起改固定 views 與初始化，OUT 路徑跟著種子變更。
- TAU 控制即時計算的 loss／機率／梯度；圖18保持保存的 tau=.5 並已明寫。
- CPC 密度比使用正值評分，softmax logit 是它的對數。

來源版本與全部本機 Notebook 連結已核。剩餘作者項目為空。

## 補充數值報告

Root 的 supplement-peer-numerical 亦已 passed：36 衍生陣列、1,985 個保存值；45 組比較、2,069 個值，0 更新。三份獨立數值報告合計 477 組、1,025,145 個比較值，覆蓋 372 陣列、1,022,745 個保存值與四模型全部 1,200 次更新。
