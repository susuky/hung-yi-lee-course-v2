# Reasoning Scaling：數學與實作交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
結論：PASS，沒有待修數值。

## 實際讀取範圍

- experiments/reasoning_scaling_examples.py：266 行全文；SHA 8ae3990dab33cfb08d4cb7f70746dac5b3cc3c4e03a2c415499da16f4d54612b。
- experiments/output/reasoning-scaling/results.json：778 行全文；SHA cd2a3ed43a36b73260e301d266a108de1d96d9b62cf4751b6c1dbf3d271e2d01。
- 本次範圍為數值程式與全部輸出；講義全文、來源影片與原幀由作者與root另外覆核。

## 獨立計算

保存於 .qa/math-reasoning-scaling-independent-review.json，共149項全部通過。三類候選以BigInt整數機率逐次加入一個樣本，分母為100^N，獨立於原程式的浮點multinomial展開；平票以分母6處理，加權分數使用整數80、60、95。

1. N=1、2、4、8、16、32、64的兩組機率設定，完整核對coverage、plurality、weighted vote、最高個別分數及機率總和。主設定(.4,.5,.1)的最高分成功條件為C不存在且A至少一個，得0.9^N−0.5^N；N64為0.00117901845777。N64 plurality為0.198892718472，weighted為0.594672193324。
2. 正確類別為最大單類機率但小於1/2的(.4,.35,.25)，N64 plurality=0.660595914341。這是三類plurality的例子。
3. 三種分數彙總、答案有理數正規化、top1與top2 margin、六候選配置、逐題平均與先平均p再算coverage均一致。dev選2+4，eval期望答對題數1.41549375。
4. 軟標籤(2/3,1/3)的sum BCE在零logits為2log2，梯度(−1/6,+1/6)。另以sigmoid與log直接計算的finite difference核對；一步後機率為(.5415704832,.4584295168)。局部算式正確與後續成功率由不同欄位明確表示。
5. PRM min／product／last各選B／A／C。固定樹下global beam保留A1、A2，最後錯答19；分子樹保留A1、B1，最後答20。兩者各生成及評分3+4+2=9個節點。
6. 2P×位置數費用、共享／不共享prompt、難度混合造成的長短分組差異、同題paired四格、123×456拆算與上下界全部相符。

## 供正文精確用語

完整候選TREE含root共有16個節點；9是每種搜尋在這次路徑上實際生成／評分的數量。已回報作者，寫「每種搜尋共評分9個節點」即可。cache費用欄對應可共用prompt KV的causal scorer，費用公式採dense 2P近似。

沒有重新執行作者的主程式，也沒有重跑任何訓練。本次以已落地資料做獨立概率與代數核對。
