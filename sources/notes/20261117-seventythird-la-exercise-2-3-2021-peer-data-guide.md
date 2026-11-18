# Exercise 2.3：資料與獨立互審指南

- BASE：20261117-seventythird-la-exercise-2-3-2021
- Lesson：invertibility-rank-exercises-2021
- 作者：/root/resume54_author
- 官方課表：la2021-fall-t02-r008；同片沿用 la2022-fall-t06-r033、la2023-fall-t06-r033。
- 影片：whAiaKCukcE，3068.331 秒。10 PDF、10 PPT、64 正文數學物件、1 備註數學物件、2 備註、102 ASR cues 已全讀；10 官方頁 native、513 候選／18 contact sheets／23 原幀 native 已讀。
- 已選18原幀與2官方補充頁，見 20261117-seventythird-la-exercise-2-3-2021-source-selected-assets.json。
- 來源完整閱讀與糾正：20261117-seventythird-la-exercise-2-3-2021-author-source-preparation.json。

## 穩定 core 與資料

- experiments/invertibility_rank2021.py
- experiments/output/invertibility-rank-exercises-2021/main/calculations.json
- 原 main：44d811b99cd44723b763e36170168b90，actual exit 0。
- 27 packets／845 exact arrays／6,475 values／45 RREF／108 row operations。

## Schema

最外層 lesson、seed、cases、fresh、counts；每個 packet 包含 label、arrays、exact、shapes、info。
所有值皆保存精確有理數字串與畫圖用浮點值。零欄矩陣以 shapes 保存正確維度。

info.row_reductions 各項保存 initial_array、pivot_columns、operations、state_arrays、elementary_arrays、left_array。
列運算採從上往下第一個非零 pivot；每一步 R_new=E R_old，最後 P=E_k...E_1、P A=R。每步的 E 與 R 均已另存。
索引採0起算，圖文的列欄編號會改用1起算。

- square_system：含核基底、P b、相容性、特解或左核無解證據；可逆時 P 即反矩陣。
- one_sided：滿欄秩用 (A^T A)^(-1)A^T；滿列秩用 A^T(AA^T)^(-1)，左右乘積分別保存。
- invertible_change：原 U 與 QU 的 RREF、係數核、復原結果。
- rank_product：保存 B 與 AB 的 pivot 集合、每個前綴的 rank、同一組欄係數；lost_basis 是 col(B)∩ker(A) 的基底，欄數等於 rank(B)-rank(AB)。
- block_diagonal：A、B、M 的全部消去，以及分塊核；兩塊可逆時另存分塊逆。
- inverse_columns：每個標準右邊與每欄解都另存，含 [A|I] 與 [I|A^(-1)]。
- cancellation：B=C+N T，N 是 A 的核基底。nullity=0 的參數填 []。
- normal_form：P A=R，Q R^T=S；保存 P A Q^T=J、P/Q 的逆和 A 的精確復原。
- rref_gram：R^T 的前 r 欄等於 R^T R 在 R 主元位置的欄；保存雙向欄重建與兩者同一核基底。
- elementary_factors：將每個 E_i 取逆，依 E_1^(-1)...E_k^(-1) 組回 A，保存每個部分乘積。
- inverse_product：(AB)^(-1)=B^(-1)A^(-1) 與同序乘積比較。
- generated_rank：用可逆初等矩陣夾住矩形 J，構造已知秩的新整數輸入，再完成兩輪消去。

## 來源細節

第66題原片右上塊寫DA，正文會寫AD並以尺寸解釋。第90題應量化所有B,C。rank「變小」寫成不增加。84(c)、86、87為同份官方教材補解；87的形狀也出現在88的口述推導。

## 定稿檔案與已執行 Notebook

- 正式來源講義：sources/notes/20261117-seventythird-la-exercise-2-3-2021-lesson.json
- 54節（48正文＋6練習）、45圖（18原幀＋2官方頁＋25實算）、36題完整解答、24題選擇題。
- practice-items.json、practice.json、mc.json、selected-assets.json、metadata.json 與 draft.html 都使用相同 BASE。
- Notebook：notebooks/20261117-invertibility-rank2021.ipynb
- 繪圖：experiments/invertibility_rank2021_figures.py
- Notebook 原程序 d6c30ba921794a28bb252c22bfbc3e1a，actual exit0；33格、16 code全執行、14 PNG，cell errors/stderr皆空。
- 作者實改原程序1700d592548e46038fe683ae402dfe1d，actual exit0；14格、27欄全部改動，14圖、零warning/error。
- 圖面局部刷新1e9fdde63f3b43e5bba29a84d6523968，actual exit0；main09/13/15/20/22、NB5/15/29、作者01/13。沿用保存數值，只執行更新renderer。
- 最後兩個caption文字修正：06指出第二支向量偏斜；20寫欄空間只有零向量。META、manifest、embedded與組裝稿已同步，無數值或圖面重算。
- 本文實際使用的完整圖片索引見 notebook-run.json；所有14張已作者native讀完。
- PPT補充原尺寸讀取：22個media、8個InkML對應封裝PNG全讀，見 ppt-native-assets.json。
- 作者已讀108張native圖：10 PDF、22 PPT內嵌圖、23影片候選原幀、25主圖、14 Notebook、14改參圖；另18接觸表涵蓋513候選。

## 四套保存數據

| 資料 | packets | exact arrays | values | RREF | row operations |
|---|---:|---:|---:|---:|---:|
| main | 27 | 845 | 6475 | 45 | 108 |
| notebook_seed93 | 27 | 851 | 6578 | 45 | 111 |
| notebook_custom | 14 | 484 | 4866 | 22 | 83 |
| author_controls | 14 | 364 | 2471 | 22 | 33 |

- main：experiments/output/invertibility-rank-exercises-2021/main/calculations.json
- notebook_seed93：experiments/output/invertibility-rank-exercises-2021/notebook-seed93/calculations.json
- notebook_custom：experiments/output/invertibility-rank-exercises-2021/notebook-seed93/editable-controls.json
- author_controls：experiments/output/invertibility-rank-exercises-2021/author-controls/editable-controls.json

## 14格可改參數

| cell | 實驗 | 可改欄位 |
|---:|---|---|
| 5 | system | A, b |
| 7 | one_side | A |
| 9 | change | Q, U |
| 11 | rank_product | A, B |
| 13 | block | A, B |
| 15 | inverse_columns | A, COLUMN |
| 17 | cancellation | A, C, PARAMETERS |
| 19 | normal_form | A |
| 21 | elimination | A, STAGE |
| 23 | gram | A |
| 25 | gram_reconstruction | A |
| 27 | elementary | A |
| 29 | inverse_product | A, B |
| 31 | generated | ROWS, COLUMNS, RANK, SEED, BOUND |

作者實際改動值與完整執行stdout保存在 author-controls.json；對應執行程式為 .qa/BASE-author-controls.py（BASE換成本篇prefix）。
COLUMN採1起算；STAGE可選RREF_A或RREF_RT。PARAMETERS須配合核基底欄數與C欄數；核為0時用[]。RANK介於0與min(ROWS,COLUMNS)。
Notebook setup把完整core與figure source嵌入，baseline為seed93，cell3已實際完成；互審可沿用保存資料，單獨實執改參格。

## 練習與原程序

- sources/notes/20261117-seventythird-la-exercise-2-3-2021-author-practice-calculations.json：36 packets／160 arrays／832 exact entries，58組275比較值。
- 原 fe1f42d7da9148ab83ec6f91b4edaab6，actual exit0；獨立SymPy精算，沒有import作者core。
- 主文刊出程式從真實HTML擷取後執行；Q36另改矩陣實執，stdout都保存。
- 主文48節，raw part1–3的節數16＋17＋15。練習raw part1/2各18題，MC24題各選項位置6題。
- KaTeX原0abd3b9c7c674798a2bd4304fd8345fe actual exit0，1129式、143display、986inline、0error／0warning。
- 原組裝767eb6ce71fc4813bbbf6cc711231f25 actual exit0。
- 所有source與數值原程序見author-qa.json、author-source-review.json；目前作者未解決finding為空。
