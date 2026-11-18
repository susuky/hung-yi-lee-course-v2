# 106 Hill Cipher 2022 獨立審閱

**狀態：passed；待修項目 0。** 新增三節通過，課表列 la2022-fall-t12-r004 保持 partial。公開 Notebook 已完整處理；SLIDE 回應 404，VIDEO 轉到 NTU COOL 登入頁。

## 已讀內容

既有 87 節、48 題完整解答、32 題選擇題與來源卡全部閱讀。2022 新取得的 22 格 Notebook、既存的 2022 參考本與 2023 原本各 22 格，程式、文字與保存輸出皆讀完。官方課表原列的三個實際 anchor 也已核對。

三個新節為 2022 入口、原金鑰完整例與匯出／打包差異。候選共 90 節、73 圖、80 題；原 87 節和所有題目保留。這批沒有新增圖或 Notebook。

## 獨立計算與實跑

以 Python 整數另寫模 31 列消去、行列式與伴隨矩陣，19 項檢查通過。金鑰行列式是 −8205，模 31 為 10，其反元素是 28。模反矩陣為：

- 第一列：23、9、7。
- 第二列：23、3、14。
- 第三列：10、7、8。

HELLOO 加密為 ZOQXT!；BAAABAAAB 加密為 EZISYD.CP；CATDOG 加密為 Z_WXUB。直接執行官方 cell 3 的 main，使用獨立實作的兩個解題函式，得到完整四行答案。

真實 IPython 9.18.1 跑過三條 history 路徑：定義後匯出；定義、原試算格後匯出；重新定義後匯出。匯出內容都跟著最後執行的整格改變。原 cell 9 實際沒有 stdout，原保存的「4」與目前程式分開記錄。原 mod_inv 在 NumPy 2.5.4 對這把金鑰產生 OverflowError，與正文相符。

另全文讀回新 ZIP 裡的答案、p1.py 與 p2.py。兩個程式各在新命名空間載入，三次呼叫得到 HELLOO、正確金鑰與 CATDOG。正文的 np.fromstring＋print 四行程式也已執行，列出正確 3×3 矩陣。

## 已修正

history 文字已改成存下「那一整格」，並說明自行加上的 print 也會存入。打包段已改成回到 2022 Notebook 設定 stu_id、執行 main，再把新答案與 p1.py、p2.py 放同層重新打包。反矩陣與 AB≡I 已分行。

最後文字在 additions、full-candidate、content-draft、patches 四份副本均已回讀。根端接續正式整合與瀏覽器檢查。

## 實際程序

- 獨立數值／原 main／history：d511c263b0834308acb065774044beb0，exit 0。
- ZIP 與刊出程式：0ed6d93bd332436cb987faf7b1024d7e，exit 0；收取 e0bf4e424e4140b9a6e4d83322152b86。
- 完整候選保留情況：3e4e9e5b169141cc8c815e3c67437b53，exit 0。
- 最後文字回讀：f7f80963c1e445f6a4e75ff9a7222b26、36e37f86faf347d99e937234d28067b4，均 exit 0。

明細放在同 BASE 的 peer-source-reading.json、peer-exact-runtime.json、peer-download-review.json 與本份 peer-content-review.json。
