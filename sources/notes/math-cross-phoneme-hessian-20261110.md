# HW2 曲率段落交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
結果：通過，作者已採用「仿射（一次）函數」精修。

## 實際閱讀範圍

- content/lessons/phoneme-classification-workshop.json：hessian-task、gradient-statistic、what-matrix、near-zero-eigenvalues、assignment-rule、run-the-checks 六節全文，練習題 7–12 與全部選項、解析。
- 修訂後講義 SHA-256：ea1211336af9b398d21d4d4f0f47acf257a41a272c340536d9ddfc847b240a33。
- sources/code/ml2021-hw02-2-source.txt，266 行全文，SHA 4140c68c9b4aae87d9af76cf13231d0741f7c7ae6717aaa1133739c35bc19304。
- sources/code/autograd-lib-hw02-reference.py，176 行全文，SHA be1ec1cb26f0b621ce932d7a492d24e221493125c54af332f4fbdbb51552a74d。
- experiments/phoneme_classification_workshop.py，373 行全文，SHA d50caca5baa14ab6c8ad8d7de22ce00074157025750561ab3c6091a39e747955。
- experiments/output/phoneme-classification-workshop/checks.json 中 hessian_toy、official_checkpoint 全部數值摘要；已讀各層正／負／近零計數、極值與容差。
- PdjXnQbu2zo 原幀 670、1605、1630、1670、1710 秒逐張全尺寸檢視，核對原規則、梯度函式、兩次 einsum、特徵值計數與示範輸出。影片其餘部分由作者完成全文來源閱讀。

## 梯度統計

原函式計算兩個 Linear 的 weight.grad 範數平均，不含 bias。key=0 float32：
第一層 .0005872441688552499，第二層 .0013025873340666294，平均 .0009449157514609396。
全部參數含 bias 的合成向量範數 .0018381427507847548。兩種定義確實落在 1e-3 的不同側。
講義與題 7、10 使用原函式統計及門檻，正確。

## 矩陣結構與完整 Hessian

LeastSquares 分支對 scalar output 形成 Jacobian；每層原碼的 BA 是每筆樣本對權重的 Jacobian，再以外積沿 batch 累加。
所以兩層各得到 G_l=J_l^T J_l，J_l 為 6×128，rank≤6，且 v^TG_lv=||J_lv||²≥0。

完整平均 MSE 的 Hessian 是 (2/n)[J^TJ+Σ_i r_i Hess f_i]。正比例係數、bias 與跨層區塊在原作業矩陣的處理方式已交代。
固定 ReLU activation pattern 的區域內，輸出對單一層權重是仿射函數，對該層權重的純二階導數為零；所以對角 weight block 與 J_l^TJ_l 成正比，跨層混合項仍存在。

原稿把該函數寫成「線性」，已請作者改為「仿射（一次）函數」，並實讀最終文字確認。

## 數值容差與秩

key=0 的兩個 Jacobian rank 實際為 1、2。
float32 嚴格正值數 60、67，平均比例 127/256=.49609375。
float64 嚴格正值數 60、62，平均比例 122/256=.4765625。
依 tau=eps×128×max|lambda|，兩種 dtype 均得到第一層 1 正、127 近零，第二層 2 正、126 近零，兩層 0 個顯著負值。
極小負值與 tau 的數量級相符；公式、表格與題 8、9 正確。

diag(1,0,0,0) 的嚴格正值比例 .25；加上三個 ±1e-10 擾動後變 .75，1e-8 容差下均為一個正、三個近零，正確。

## 兩個小函數

L(a,b)=(ab−1)^2：
H=[[2b²,4ab−2],[4ab−2,2a²]]，在原點為 [[0,−2],[−2,0]]，特徵值 −2、2。
原點 loss=1，(.1,.1) 為 .9801，(.1,−.1) 為 1.0201，均正確；負曲率來自殘差乘上模型輸出的二階項。
L(a,b)=a²：
原點為全域最小，H=diag(2,0)，嚴格正值比例 .5，沿 b 軸完全平坦。題 11、12 與正文一致。

## 原作業分支

g<1e-3 且 ratio>.5 → local minima like。
g<1e-3 且 ratio≤.5 → saddle point。
g≥1e-3 → none of the above。
670 秒原幀明確包含兩個等號邊界；1710 秒示範 gradient norm 約 .0722，走第三分支。
作者把原規則作答與實際特徵值、沿方向移動的 loss 解釋接在一起，數學銜接一致。
