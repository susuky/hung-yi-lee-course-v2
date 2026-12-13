# 微調與遺忘：數學與實作交叉覆核

日期：2026-11-10  
校閱：math_lessons  
結論：指定數學範圍通過，82 項獨立核對全部通過。

## 實際閱讀

完整讀完 experiments/finetuning_forgetting_examples.py 337 行，現 SHA 5df9e2f96fb1338fd694d85f82bcf8121f482935bb0866b760431e414a26b506。作者回報原執行 SHA ffef20667e67410e8ee3b326585bf8909452cdab95765f7f32a31b539e344d80 到現版的差異為 docstring 精確化及圖的 y 軸範圍；數值程式未變。

experiments/output/finetuning-forgetting/results.json（SHA ed4f7e84119bada078c926da86b2c1d34a1ad9a886328ebc437083cdfbd278e8）全部語義群組已讀，包含六組 8×8 最終更新矩陣、各 21 個 checkpoint、27 個原作者核對與 token 各位置梯度。指定範圍外的論文表格在此只核已有數字的加減乘除；原始論文與原幀由作者和 root 覆核。

獨立驗算程式：.qa/math-finetuning-independent-review.py，SHA 2fcd38bea6ed810fbe60e020a860391ee923ad253d8ddd9a74fadfdfb901f3c1。  
結果：.qa/math-finetuning-independent-review.json，SHA 49e0fc939d5602e3be830b659b31c6c11d73d4430440df128a314cf700676cce。  
執行 process bae0da75da044b96889715527235d381，exit 0，輸出讀至 cursor 1220。此次只做矩陣／代數運算與保存權重的評估，未重跑訓練。

## 逐項核對

1. 一維目標 \(L_{\rm new}+\lambda L_{\rm old}\) 的最優解為 \(w=4/(1+\lambda)\)。在 \(w=1,\eta=0.1\) 新梯度為 −3；舊損失的一階增量 0.3、曲率增量 0.045，合計 0.345。舊最小點 \(w=0\) 的一階項為零，更新後的舊損失仍由二階項得到 0.08。
2. LoRA 採 \(\Delta W=sBA,\ s=\alpha/r=2\)。令 \(G=\partial L/\partial W\)，手推得到 \(\partial L/\partial B=sGA^\top\)、\(\partial L/\partial A=sB^\top G\)。初始 B=0 時 A 梯度全零，B 梯度為 [[0.6,−0.855],[−0.1,0.58],[1.25,−1.625]]，norm 2.3749842105；第一次更新 B 後，第二次 A 梯度 norm 0.292778623、B 梯度 norm 1.540718825，與保存輸出吻合。4096×4096、r=16 的參數比為 1/128。
3. 獨立建立全部 64 個六維 Rademacher 輸入，直接算出 rank-2 聯合解在新舊任務的 loss 都是零。另用 NumPy least-squares 求出 new-only 最小 Frobenius norm 解：第一列兩個 1，第二列兩個 0.5；舊任務 loss=0.625，新任務=0。
4. 以相同 seed 826 重建 4096 筆 heldout，逐一讀入保存的六組最終矩陣重算新舊 loss 和全部奇異值，全部吻合。訓練預算均為 400×64=25600 次樣本呈現；replay 配比 19200 新＋6400 舊，new-only 為 25600 新。r=1/r=2 更新矩陣的秩上限均符合。
5. rank-1 的理論最小新 loss=0.5，適用等權 64 點／單位共變異數期望；保存權重在 64 點上分別為 0.504388214、0.505848042。在有限高斯 heldout 上分別為 0.482696778、0.483802067。full new-only 舊 loss 的期望 0.625，該 heldout 的實值 0.628448865。已請作者在正文標出這些數字的評估集合。
6. 逐位置遮罩的 retained mean NLL=0.400367436；分母用原 6 個位置時為 0.266911624。以明寫的遞迴 \(h_t=0.5h_{t-1}+E[x_t]\) 手算 logit 梯度及跨位置鏈式法則，得到 embedding 梯度 [0.180322771,−0.100601590,−0.201203181,0]。中間 target 的直接 logit 梯度為零，保留的「家」輸入仍參與後續「好」的預測與梯度。全文前綴預測「好」的機率 0.299637696；刪除「家」後為 0.278787011。
7. 50 筆舊／1000 筆新是 5% 的 old:new 筆數比，混合樣本比例為 1/21=4.7619%。舊資料每筆 300 個 target tokens、新資料每筆 100 個時，舊 token 比例為 3/23=13.0435%；對應 relative loss 權重分別為 0.05 與 0.15。
8. 原文數字的算術：8.0−3.6=4.4 percentage points；44.7×0.69=30.843、44.7×0.942=42.1074。來源表格的定位與版本由作者另存。

正文的主要可用結論是：固定更新預算下，rank 限制決定可表達的更新形狀，replay 改變訓練目標中舊任務的位置；兩者的效果可由保存的矩陣和新舊 loss 分開計算。數值與程式目前無待修項。
