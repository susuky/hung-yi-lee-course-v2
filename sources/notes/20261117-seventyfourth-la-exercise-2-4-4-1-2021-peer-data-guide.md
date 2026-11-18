# 第 74 批：兩份講義的數值介面（early）

更新：2026-11-17。作者 /root/resume_orthogonal_basis53。主資料已生成；Notebook 與圖面正在接續製作，完成後補入本指南。

## A：秩、轉置、消去矩陣

- Lesson：matrix-rank-transpose-exercises-2021
- 作者檔案 prefix：20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose
- Core：experiments/rank_transpose2021.py
- Main：output/matrix-rank-transpose-exercises-2021/main/results.json 與 arrays.npz
- 原執行：2e1cd9f2e16b46ae8f78b1e23e552fe7，實際 exit 0。
- 保存 40 cases、416 arrays、2579 個精確矩陣元素。

函式：left_case、right_case、product_case、transpose_case、prefix_case、right_solve_case、transform_case、family_case、similarity_case、symmetric_case、scaling_case、basis_case、factor_case、two_sided_case、rectangular_inverse_case、transpose_product_case。

row_reduce 回傳 R、累積左乘 E、pivot 索引、每一步 R/E、列運算。EA=R；有 trace 的 packet 用 state_00/left_00 等欄位保存全部中間狀態。product_case 另算 im(B) 與 ker(A) 的交集，rank(AB)=rank(B)-交集維度。right_solve_case 消 [B.T | A.T]，右半邊轉置即 X，XB=A。transform_case 的滿列秩分支保存原 A 的 pivot columns C 和 C^-1；非滿列秩分支保存縮放最後零列後的第二個 P。family_case 用 P=E+H N.T，其中 N 是 ker(A.T) 的基底。

## B：子空間的像、逆像與和

- Lesson：subspace-image-preimage-exercises-2021
- 作者檔案 prefix：20261117-seventyfourth-la-exercise-2-4-4-1-2021-subspaces
- Core：experiments/subspaces2021.py
- Main：output/subspace-image-preimage-exercises-2021/main/results.json 與 arrays.npz
- 原執行：5bc860a7eafc47739d8f6ca1b3897bc0，輸出 passed；正觀察程序結束。
- 保存 32 cases、382 arrays、1372 個精確矩陣元素。

函式：image_case、preimage_case、equalizer_case、sum_case、decomposition_case、union_case、affine_case、closure_case、inverse_relations_case、chain_case。

所有 V/W 以欄向量作生成向量；允許相依或零欄。basis 取獨立原欄。image_case 的 restricted_kernel 是 A 對 V_basis 的係數核；乘回 V_basis 得到 V 與 ker(A) 的交集。preimage_case 先求 W 的左消去方程 H，再求 ker(HA)；另保存 [A|-W] 的核投影作可讀對照。dim preimage=dim ker(A)+dim(W∩im(A))。sum_case 保存交集及分解係數核；decomposition_case 以獨立 V/W 基底求一組解。union_case 當兩者互不包含時保存各取一向量的加法反例。affine_case 的 b=0 才包含零，矛盾方程得到空集合。

## 保存格式

results.json 頂層有 lesson、counts、cases。各 case 為 kind、info、matrices。

每個矩陣保存：
- shape：[rows, columns]，空基底如 3×0 仍保留正確形狀。
- values：逐列精確分數字串。
- array：NPZ key，格式 case_name__matrix_name。

NPZ 為上述精確分數的 float64 讀圖值。數學結果請依 values 和 shape 解析；不要從四捨五入顯示表反推。

Core 的 verify 是已執行例子的等式核對。Peer 請直接獨立推導與重算保存結果，不呼叫 main/build 重做既有資料。

## 來源範圍

共同來源：
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-root-source-preparation.json
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-author-source-reading.json
- .qa/20261117-seventyfourth-la-exercise-2-4-4-1-2021-source-native-evidence.json
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-author-selected-frames.json
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-subspaces-author-selected-frames.json

作者已全文讀 24 PDF、20 PPT、20 OMML、全部 notes、31 PPT 圖片原尺寸、48 contacts、227 ASR。43 採用原幀原尺寸全讀（A31、B12），另 B 採用官方4.1 PDF5/6。

長片 VNOUKQkagCk：
- 3186.094–3848.637 為已宣布的下課休息。
- 5058.678–5397.468 為斷線；官方短補片 n4xpUvXUnn4 的1056–1372秒補 Q87/88。
- 短補片另完整重講 Q83(a,b)。
- 4.1 實際錄影講定義、Q97與Q98；Q99與Q100取官方PDF/PPT手寫證明。
- 長片課後問答含 [B A] 的乘法順序、Exercise2.1 Q68 對稱乘積、左右乘對角矩陣。
- 4.1 PDF7是最後的列/欄縮放補圖，歸入A。
