# Exercise 2.3 獨立互審

狀態：passed。審閱者：/root/resume54_peer。

## 計算與 Notebook

四套作者保存資料與 14 格實際改參結果，使用獨立 Fraction 逐步列運算、SymPy 精確矩陣運算重算。另將 36 題的輸入重新依題意寫入，覆核全部保存答案。總計 132 個資料組、3,043 個陣列、22,998 個值、4,604 個中介敘述值；156 次 RREF、358 步列運算逐步相符。

14 個可改實驗的 27 欄全部改動，在新 kernel 實執 setup 與 14 個實驗格。8.238 秒完成，14 張圖、格內 error/stderr 皆為空。無解、左右逆均不存在、零向量、零核、零秩、單列／單欄、前導零欄、無列運算與可交換矩陣均已實際呈現。

兩段刊出程式直接由 HTML 抽出並執行，R、J、rank 與還原恆等式符合獨立結果。

## 來源、內容與圖

完整閱讀 10 頁 PDF／10 頁 PPT 語意及備註／102 段 ASR；48 主節、36 題完整解、24 題選擇題全部逐式讀完。81 張圖均以原尺寸逐張檢視：10 官方頁、18 原幀、25 主圖、14 預設 Notebook、14 實際改參圖。

剪切圖說已明確指出第二支向量偏斜；零矩陣圖說已寫成欄空間只有零向量。figures、manifest、Notebook、selected-assets、lesson、draft 六個副本已 fresh 讀回，舊文字已移除。Q86 的 1≤i≤r 範圍也已讀到最終成稿。

## 原程序

- 獨立四套重算：f08aa33b84f042eeb25647f651995ab9，actual exit 0。
- 全控制實改：9722a78cb1d14ce58fcc9becb4f74de5，actual exit 0。
- 36 題與刊出程式：ed9c3be1a5f14902ab70481fe3d8ce41，actual exit 0。

完整個案、逐圖記錄與已解決 finding 見同 BASE 的 peer-independent-numerics、peer-controls、peer-practice-independent、peer-native-review、peer-source-reading、peer-content-review。
