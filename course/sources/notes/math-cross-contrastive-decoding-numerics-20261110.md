# Contrastive decoding 數值交叉覆核
日期：2026-11-10
覆核者：math_lessons
結果：PASS

## 實際閱讀範圍

- experiments/contrastive_decoding_examples.py：253 行全部閱讀，SHA-256 8686d64c57aea83d32bde838f41799067cb17b4f06e03bd541d554f904a4f50d。
- experiments/output/contrastive-decoding/results.json：397 行全部閱讀，SHA-256 5ed5d808a11c94986acfa2d393188adbea6f4e81d9e754a45dbd143790de62cf。
- 原結果的 24 項 checks 全為 true。作者程式未重跑；本次用獨立 JavaScript 算術與另建的精確小例子核對。
- 本紀錄覆核程式、數值與其數學條件。講義全文與原片影像由 root、作者另行保存閱讀範圍。

## 已逐組核對

1. 四個 token 的 p=[.5,.3,.19,.01]、q=[.8,.05,.149999,.000001]。general guidance 為 (1+s)log p−s log q；s=1 對應 p²/q。未遮罩的最後一詞機率約 .9770093265，套 p≥.1 max(p) 後為零，其餘三詞歸一化為 [.1327996828,.7649261730,.1022741442]。original CD 的 log p−log q 歸一化則為 [.0791973809,.7602948570,.1605077621]，兩個分數定義在程式中分列。
2. logit 加上各分支的常數只會為組合分數增加一個共同常數，softmax 結果保持；直接做機率差會出現負數。候選排序切換的 s=.22585284201987801 已獨立重算。
3. DoLa 使用機率分布的 Jensen–Shannon divergence，對數底為 e。三候選 JSD 為 .0912402671566、.0052056404941、.00141876519593，選第 8 層；以成熟分布除以選定早層分布，再歸一化，得到 [.72,.10,.18]。核過 0 值與歸一化處理。
4. VCD 的四個示意 raw scores 為 20.87、17.06、7.80、11.03；程式沒有把這四個展示詞當成完整詞表機率。entropy 三列為 .1677005368、1.3858942544、.9404479887，門檻 1 只有中間一列觸發。
5. prompt 64、output 32 的主分支 token 工作量為 95，雙分支額外 95。觸發位置 5、11、23 重算的前綴量是 68+74+86=228；三次各加 3 個負分支 suffix 的量是 9，因此包含 suffix 的額外總量為 237。已把「228 是前綴」回報作者；作者確認正文與 playground 明列 228／237。
6. 兩層 causal attention cache 程式逐行核對：每層先取舊 K/V，再拼本次 chunk；negative branch 的臨時 cache 不回寫原 cache；位置偏移與 causal mask 範圍一致。negative cached/full 差為 0，discard 後 real cached/full 最大差 2.22e−16；錯誤保留負分支差 .3853941367；改早期 prefix 卻沿用舊 cache 差 .0401519178，原 cache lengths 維持 [6,6]。
7. 獨立重建一維、兩層、q=k=0 且 v/o=1 的 causal attention：prefix=2 的兩層 hidden 為 4、8；臨時負分支 6 為 10、17；捨棄後接 real token 1 為 2.5、5.75；保留負分支則為 4、10。這個精確例子驗證了相依關係，使用不同數值與不同程式於作者測試。

機率／JSD 的獨立重算最大差為浮點捨入量級（約 1.11e−16）。完整獨立數值保存在 .qa/math-independent-contrastive-decoding-20261110.json。

## 結案

全部指定數值、符號與 cache 邊界通過。唯一文字澄清「228 前綴、237 含 suffix」已由作者納入；不需更動原主實驗數值。
