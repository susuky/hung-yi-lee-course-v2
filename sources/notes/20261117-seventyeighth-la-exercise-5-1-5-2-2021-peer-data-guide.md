# 特徵值與特徵多項式：獨立互審資料指南

Lesson: eigenvalue-polynomial-exercises-2021
作者：/root/resume54_author
父 claim：sources/production/20261117-seventyeighth-la-exercise-5-1-5-2-2021.json（root維護，沒有子claim）

## 已穩定的精確資料

- 核心：experiments/eigenvalue_polynomial2021.py
- main：experiments/output/eigenvalue-polynomial-exercises-2021/main/calculations.json
- main 原程序 225d09e016dc4e96a04412ef57be3400；觀察 a2353e51f2774bfaab6c955aead05b24，actual exit_code=0、has_more=false。
- 35 packets／2,061 exact arrays／10,080 exact values／108 RREF／205 row operations。
- 20 個矩陣含非零虛部；主要來自最後的90度旋轉例。
- 不重建main；讀保存數據以獨立方式覆算。

## Packet格式

每個packet有label、kind、arrays、imaginary_arrays、exact、shapes、info。
exact以SymPy可解析字串保存每項；shapes明列空矩陣的列欄數。
arrays存同一矩陣的實部浮點展示值。imaginary_arrays只列出有非零虛部的矩陣；未出現的key，其虛部全為零。複數例可由exact核對實部與虛部，不能只比較arrays。

info.row_reductions逐次列出initial_array、rref_array、left_array、kernel_array、pivots、free_columns、operations、state_arrays、elementary_arrays。保存每一步E、目前矩陣、總左乘P、核基底、PA−R與MN殘差。
特徵多項式一律f_A(t)=det(A−tI)，係數陣列按最高次到常數排列。多項式作用格的coefficients_ascending則明列由常數項往高次。

eigen_data保存每個λ的代數重數、幾何重數、A−λI完整消去與核基底。scale=0及重根合併分支皆保留。transpose中的left_right_products是UᵀV；實數例就是通常的內積，複數則為轉置雙線性配對。

## 來源已讀

20261117-seventyeighth-la-exercise-5-1-5-2-2021-author-source-checkpoint.json：
22 PDF完整文字、15 PPT／71 OMML／1則備註、42內嵌PNG原尺寸皆已讀。主PDF22原頁由root全讀，作者另親讀採用10頁及81/83/84全部追加頁。
79-owned補錄_M_CzU7iwRI全25 ASR已讀，原生11幀已讀並採用；來源範圍0–758.642358秒、實際口講Q81/Q83。Q84只換到題目，推導列為書面補解。
原11/26 Drive錄影404持續保留missing，整體source_read_complete=false。補錄單獨scope_read_complete=true，owner仍屬79。

## 計算涵蓋

零向量與特徵空間、單位/零算子、可逆與0特徵值、倒數、列和、正負次方、冪零鏈、兩/三/一般互異λ隔離係數、常數/leading/trace係數、−A符號、4階和5階重數枚舉、cA含c=0、轉置左右向量配對、P⁻¹特徵基底搬移、重根基底換欄、同多項式不同幾何重數、A+cI、p(A)、廣義核增長、複數根、4組seed98新相似矩陣。

## 組裝進度

54主節、36詳解、24MC均已完成並經root全文閱讀。正在完成native圖面與組裝。

## 已執行 Notebook 與改參

- Notebook：notebooks/20261117-eigenvalue-polynomial2021.ipynb
- 整本原程序 5afe0683d864462e9daa8fd7c1318ec7，親讀 actual exit_code=0；41 cells／20 code／18 PNG，cell errors/stderr 為空。
- seed99 基準：experiments/output/eigenvalue-polynomial-exercises-2021/notebook-seed99/calculations.json，35 packets／2061 arrays／10080 values／108 RREF／205 rowops。
- 預設可改格：同資料夾 editable-controls.json，18 packets／988 arrays／5005 values／54 RREF／102 rowops。
- 所有18格、47欄作者實改：原 c4c32ef14ce34e18b9ea00bc8c5a516b actual0，18 PNG，cell errors/stderr為空。
- 作者改參資料：experiments/output/eigenvalue-polynomial-exercises-2021/author-controls/editable-controls.json，18 packets／934 arrays／7023 values／51 RREF／98 rowops。
- 四套合計：106 packets／6044 arrays／32188 values／321 RREF／610 rowops。
- spec：.qa/20261117-seventyeighth-la-exercise-5-1-5-2-2021-notebook-spec.json；包含18組defaults、每格parameters與author_changes。
- 控制索引：sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-notebook-controls-index.json。
- 預設輸出索引：sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-notebook-run.json。
- 改參結果索引：sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-author-controls.json。
- 改參為新kernel實執setup＋18格，保留原Notebook；.qa/20261117-seventyeighth-la-exercise-5-1-5-2-2021-author-modified-notebook.ipynb可直接閱讀。
- Notebook格1載入embedded來源，格3為已完成seed99基準；實驗格5,7,...,39。peer請沿保存基準，不再執行格3。

## 圖與完整題文

- figures：experiments/eigenvalue_polynomial2021_figures.py，28張主圖原84b926d512be447392d865cf1c7de175 actual0；manifest在main/figures/manifest.json。
- 54主節：.qa/BASE-author-part{1,2,3}.json，每份18節；BASE請代入本文件同prefix。
- 36完整解：.qa/BASE-practice-part{1,2}.json，每份18題。
- 24MC：.qa/BASE-mc.json，答案各位置6題。
- 原錄影404、追加影片owner79與逐段範圍請按來源checkpoint保留。
- 練習數值：sources/notes/BASE-author-practice-calculations.json，原1d83fec44a16418fa2a8a45f69a8e9ed actual0；32計算群／119矩陣向量／543精確值，100組286值比較，兩段正文刊出Python已抽出實執且stdout吻合。
- 練習檔的cases各有exact／shapes；與核心分開計算，不import作者core。


## Final author handoff

# 特徵值習題作者交接

完整稿：sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-lesson.json
預覽：sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-draft.html
Notebook：notebooks/20261117-eigenvalue-polynomial2021.ipynb

## 內容

54 主節、6 組練習，共 36 題完整解答與 24 題選擇題。49 張圖包括 11 張原影片幀、10 張官方頁面與 28 張實算圖。
Notebook 41 格，20 格程式實際執行、18 張輸出圖；18 個實驗的 47 個參數全部另改新值執行。

## 資料與審讀

四套保存資料共 106 packets、6,044 arrays、32,188 個精確值，321 次 RREF、610 個列運算步驟。60 個複數陣列另外保存實部與虛部。
練習另存 32 組、119 arrays、543 個精確值，兩段刊出程式均抽出實際執行。
作者已逐張讀取 28 主圖、18 預設 Notebook 圖、18 改參數圖，以及 42 PPT 內嵌圖、15 官方原頁與 11 原幀。
KaTeX 共 719 式、111 display，錯誤與警告為零。Root 已全文讀完 54 主節、36 詳解、24 MC 與 49 圖說。

## 來源範圍

原 11 月 26 日錄影的 Drive URL 回傳 HTTP404，primary 與 overall source_read_complete 保持 false。
官方兩份 PDF 共 22 頁與 PPT 15 頁已完整讀取。12 月補錄 _M_CzU7iwRI 全片 758.642358 秒、25 ASR cues 已讀，實際講 Q81、Q83，結尾只顯示 Q84 題目。
這支補錄的 ownership 留在第 79 批，來源 mapping 另標 additional_source。

## 最後局部修正

同根左右向量圖題已按實際條件顯示。無可行重數分配顯示明確文字；相似矩陣圖採「特徵向量」；核維度圖採通用標題；複數表顯示 i 與 −i。
原程序 e8182db555314de087fca0ecb42cbd9f 已實際 exit 0，只刷新受影響輸出，所有計算資料保持原值。
其他原程序與完整路徑見 sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-handoff.json、sources/notes/20261117-seventyeighth-la-exercise-5-1-5-2-2021-author-qa.json。

目前交由 /root/resume54_peer 完成獨立 native 與全文互審；正式 catalog/routes/課表由 root 整合。
