# 2019 HW5 線性回歸交接

目標 least-squares-workshop。保留原 39 節／35 圖／30 題，新增 5 個短節、2 張實算圖與 1 本可改參數 Notebook；候選為 44 節／37 圖／30 題／18 張來源卡。

## 本次差異

- lg.py 的三個 TODO、原 reader 與 main.py 已實跑 N=6 及 N=1–48。
- 2019 每月從測試區塊第 N 小時起評分，全年 3000−12N 筆；共同時刻固定第 48 小時起，共 2424 筆。
- 2018／2019 兩年 157680 個測量值相同。欄位與權重同步重排後，六小時逐筆預測最大差約 2.84e−14。
- 原曲線最低 N=4、MSE 23.35757230；共同時刻最低 N=5、24.19064739。48 組共同 MSE 與 2018 最大差約 1.18e−12。
- 作者預設／改參數兩本 Notebook 各 22 格／11 code 完整執行；同行第三組另換 [3,12]／12／12／36 並獨立重算。

## 合併

讀 additions.json。existing_replacements 只把舊導讀的「接在本篇最後」改為「接在後半部」；欄位為 old_text／new_text。source_read_appends 延長既有 numpy-lstsq 的 read，四張新卡另合併。官方 HW5 入口是 la19-entry。五個新節依 after_section_id 接在 la18-report-and-run 之後。

這批來源為 Notebook／程式作業，兩圖由已執行的實驗產生。原始 8 格與 stored outputs、2 個 Python 原檔、2 份 CSV、舊 39 節／30 題、舊 Notebook 42 格與 10 圖皆已讀。

原 reader N=1／6／48 的完整矩陣與本次組窗相同，原 main.py 48 組 MSE 也逐項吻合。作者數值 109 項／13 組結果、預設 Notebook 196 項、改參數 12 項通過；候選 159 項與 28 個 KaTeX 公式通過。兩張正文圖、兩張改參數圖及原 main.py 的 result.png 已原尺寸閱讀。

完整路徑與實際 process／observation 見 20261118-hundredthirtyeighth-la-linear-regression2019-handoff.json。正式共享檔案由 root 整合。
