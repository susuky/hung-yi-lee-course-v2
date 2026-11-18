# Exercise 1.7.2：獨立互審資料指南

作者已完成全文、36 詳解、24 MC 與已執行 Notebook。請沿用保存資料；原程序與最終清單如下。

## 身分與來源

- BASE：20261117-sixtyseventh-la-exercise-1-7-2-2021
- Lesson：linear-independence-proofs-2021
- 主要課表列：la2021-fall-t02-r004。相同原片及材料另見 la2022-fall-t05-r050、la2023-fall-t05-r050。
- 原片 5_Y76_aFtVE：1931.193 秒、1280×720，65 ASR cues 全讀。
- PDF／PPT：la2021-1-7-2，各 8 頁／張；45 個數學物件，沒有 notes。
- sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-source-preparation.json / .md 已完整保存來源範圍。
- 錄影實際講 89、93、94、95、96；官方 PDF 的 86、87 會明列本講補解。
- 已讀 11 contacts、21 native 候選，採 18 原幀與 PDF 第 2、3 頁；原圖說已由作者與 peer 分別核對。
- 87 的和差等價按有標號的兩欄敘述。literal set 在 v=0 時會去重，必須另外區分。
- 95 原口述在 1171–1315 秒明確保留 k 個欄位置。96 原投影例保留為欄向量示範，另提供像互異的修正版。
- 86 的必要條件延伸會註明保留 k 欄或相同 span。

## 核心及原程序

- experiments/independence_proofs2021.py
- experiments/independence_proofs2021_figures.py
- experiments/output/linear-independence-proofs-2021/main/calculations.json
- Main 原 38bb791fddff44f8866d73f894ca165f 已親讀 actual exit 0：
  30 packets（24 cases＋6 fresh）、1,110 arrays、4,982 values，全為 exact arrays；
  70 RREF、195 筆實際 row operations。
- 來源取得 df3eeb1e515f467db77bdf46058e2fe1 actual 0；原影片 b19430623135430c993a38b5923f0d52 actual 0。
- 原 ASR 5dfce732eb60465cbd467986812d835c actual 0；全文讀取 671ec49caa2541fbbb972180ee7babd4 actual 0。
- 候選幀 7251b7426e0648e1a736e0d81dac29d7 actual 0：323 frames／11 contacts。
- source complete 676ab398c1584d4da22872095d6fdf9b actual 0。
- Peer 來源精算沿用其獨立檔案：16 組／62 矩陣向量／340 精確項目，f87782ab9a2846e49dff31af8c150524 actual 0。

## Schema

主文件是 {lesson, seed, cases, fresh}。
每個 packet 是 {label, arrays, exact, shapes, info}。所有 arrays 都是二維，exact 存同名有理數字串。
零空間只有零向量時，以 k×0 的空基底矩陣保存；shapes 保留維度，請不要把空基底視為一欄零向量。
info.row_reductions 保存每次消去的 operation、對應 state_array 及零起算 pivot columns。
每個 row operation 後的矩陣都保存了；它們與最後 RREF 是真正的數值資料。

## 主題與函式

| 函式 | 主要參數 | 核心結果 |
|---|---|---|
| analyze | U | RREF、核、rank、欄位去重 |
| scaling | U, scales, old_coordinates | U D、縮放後零組合、座標解 |
| representation | U, target, parameters | 無解證據、唯一解或整族係數 |
| mapped | U, A | A U、核擴張、被消掉的子空間、去重 |
| carry_relation | U, A, coefficients | 原係數在輸入與輸出的殘差 |
| exchange | U, coefficients, replace_index, old_coordinates | 換欄矩陣 T、det T、座標與 span |
| mix | U, T, old_coordinates | 方形或矩形係數混合 |
| sum_difference | U | 和差矩陣、平方 2I、還原原欄 |
| parameter_sweep | U, values | 精確代入不同 t 的 rank |
| generated_example | n, k, seed, bound | 從單位塊產生可重算的新資料 |
| nonlinear_counterexample | values | 加入平方特徵後的相依性 |

原課投影：U=[[1,1],[1,1],[1,-1]]，A=[[1,0,0],[0,1,0]]。
符合 distinct 的修例：U=[[1,2],[1,2],[1,-1]]，同一個 A。
所有實驗都保留欄位置；W_unique 與 W_grouping 才是明確去重的分支。

## 最終成品與數據

## 成品

46 節含 40 節正文與 6 節練習；36 題完整解答、24 題附解析選擇題。38 張圖包括 18 張原影片幀、2 張官方教材頁和 18 張實算圖。正式 lesson、可預覽 HTML、metadata 與所有圖說均在本 prefix 下。

- 講義：sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-lesson.json
- 預覽：sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-draft.html
- 圖與來源：sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-selected-assets.json
- Notebook：notebooks/20261117-independence-proofs2021.ipynb
- 作者 QA：sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-author-qa.json
- Peer 資料指南：sources/notes/20261117-sixtyseventh-la-exercise-1-7-2-2021-peer-data-guide.md

## 來源與解題條件

8 頁 PDF、8 張 PPT、45 個數學物件、65 段完整 ASR 已全讀。原片實際講解 89、93–96；官方第 86、87 題標成補解。323 個候選幀、11 張 contact sheets 已檢視，21 張候選原尺寸閱讀，採用其中 18 張。

所有計算保留有標號的欄位置。第 87 題另寫清楚 literal set 去重的 v=0 邊界；第 95 題保留原課的欄位置證明，再說明 distinct 的作用。第 96 題保留原例並另算像互異且非零的反例。第 86 題的必要條件明列保留 k 欄或相同 span。

## 實算與執行

四套作者資料合計 92 packets、3,253 exact arrays、15,181 values、206 次 RREF、550 筆 row operations。Notebook 37 格含 18 格實際執行 code、16 個 PNG、16 組可改實驗及 36 個參數欄位；作者已實改全部 36 欄。數值 peer 已獨立覆算四套保存資料，再執行自己的 16 組新參數。

31 題數值練習保存 138 arrays、492 exact entries，刊出的程式已實際執行。816 個 KaTeX 公式零錯誤、零警告。

## 圖面與最後修改

18 張主圖及 16 張作者改參圖已原尺寸讀完。三維圖以固定色彩圖例辨認向量，座標保留端點刻度；solution 圖挑選能分開實際非共線箭頭的視角。最後只實執 Notebook 11／17／19／21 格，既有數值保留。所有 default Notebook 圖另由 peer 原尺寸審閱。

- Whole Notebook 原程序：dbae16bcf3be47ca8ccab11afa45fc96，actual exit 0。
- 36 欄改參：5e9cfa6535f34b18b68e7e08df2d03ae，actual exit 0。
- 最後圖例與 NB 局部執行：3aa9d4b3b6c84b15872dd527e7adac2c，actual exit 0。
- 最後組裝：10f2c4068a764d28bf19b6b9a8ee2f61，actual exit 0。

root 已讀完全部正文、36 詳解、24 MC 與 38 圖說。後續由 root 接正式整合、瀏覽器檢查與 strict build。

## 可改參清單

| 實驗 | Cell | 可改參數 |
|---|---:|---|
| independent | 5 | MATRIX |
| dependent | 7 | MATRIX |
| scaling | 9 | U, SCALES, OLD_COORDINATES |
| unique | 11 | U, TARGET |
| many | 13 | U, TARGET, PARAMETERS |
| carried | 15 | U, A, COEFFICIENTS |
| source_projection | 17 | U, A |
| distinct_projection | 19 | U, A |
| restriction | 21 | U, A |
| sets | 23 | U, A |
| exchange | 25 | U, COEFFICIENTS, REPLACE_INDEX, OLD_COORDINATES |
| sum_difference | 27 | U |
| mix | 29 | U, T, OLD_COORDINATES |
| parameter | 31 | U, VALUES |
| generated | 33 | N, K, SEED, BOUND |
| nonlinear | 35 | VALUES |

## 保存數據

- main：experiments/output/linear-independence-proofs-2021/main/calculations.json；30 packets／1110 arrays／4982 values。
- notebook_seed87：experiments/output/linear-independence-proofs-2021/notebook-seed87/calculations.json；30 packets／1094 arrays／4721 values。
- notebook_editable_defaults：experiments/output/linear-independence-proofs-2021/notebook-seed87/editable-controls.json；16 packets／519 arrays／2040 values。
- author_changed_parameters：experiments/output/linear-independence-proofs-2021/author-controls/editable-controls.json；16 packets／530 arrays／3438 values。

## 最後原程序

- main：38bb791fddff44f8866d73f894ca165f，actual exit 0。
- main_figures：429541763b434697bcce25870170c3c6，actual exit 0。
- whole_notebook：dbae16bcf3be47ca8ccab11afa45fc96，actual exit 0。
- author_modified_parameters：5e9cfa6535f34b18b68e7e08df2d03ae，actual exit 0。
- practice_exact_and_published_program：7b75abae52ff48b39a139ee971b5bba9，actual exit 0。
- math：d67e2817df2844d3b45eeef16561c8b0，actual exit 0。
- solution_camera_local_execution：4d05b5150be94b7e8104b7c1225b2220，actual exit 0。
- final_3d_legend_local_execution：3aa9d4b3b6c84b15872dd527e7adac2c，actual exit 0。
- final_assembly：10f2c4068a764d28bf19b6b9a8ee2f61，actual exit 0。
