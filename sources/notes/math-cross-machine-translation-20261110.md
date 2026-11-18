# HW5 數學與原 class 交叉覆核

日期：2026-11-10；校閱者：math_lessons；結果：通過本次指定範圍，無新增修改項。

## 實際閱讀

- experiments/machine_translation_workshop.py，全部 529 行；SHA256 32e8ea767f30dfb268e09423a00ec191fa3ab7a53fca7f70f1c7b9fedd63b705。
- experiments/output/machine-translation-workshop/checks.json，全部 509 行；SHA256 64d2c288f690acf00684cc9392d25adee33af05bf110f1f065bfc9959bf3308e。
- sources/code/ml2021-hw05-zh.ipynb：完整讀取原 cell 51 RNNEncoder、54 AttentionLayer、57 RNNDecoder、68 LabelSmoothedCrossEntropyCriterion、70 NoamOpt。
- Root 已接手正文全部 21 節、來源與圖說覆核；本紀錄為原 class、helper 與實跑數值交叉核對。

## 核對結果

1. 原 attention 的 query 是 decoder 目前輸入 token 的 embedding 投影。先算 attention，再 concat、Linear、tanh，才進單向 GRU。原碼 score 未除 sqrt(d)。矩陣列向量慣例可寫 q=e Wqᵀ、a=softmax(q Hᵀ+mask)、c=aH、z=tanh([c,e] Wcᵀ)，與原 nn.Linear 和 bmm 相符。
2. 原雙向 GRU 直接處理補齊後序列；padding_idx 讓嵌入列為零，GRU 的 recurrent 轉移仍會隨零輸入前進。實驗沿原 class 得單句／左補齊 batch hidden 差 0.360241532，logits 差 0.332760304；右補齊並 pack 後 logits 差 1.788139e−7。修正 helper 的 pack/pad_packed_sequence 與方向 hidden 合併相符。
3. 來源 padding 在 attention score 用負無窮遮住，padding 權重實跑為 0，三列權重合計約 1。
4. 原 decoder incremental cache 保存 prev_hiddens、後續只餵最後一個 token；完整前綴與 incremental logits 差 1.341105e−7，符合程式。
5. Label smoothing 原式為 (1−ε)NLL+(ε/V)sum(−logp)，ε=0.1、V=5 時目標類為 0.92、其他各 0.02。PAD 目標位置的兩項 loss 都遮成 0。原 class、小 helper、PyTorch cross_entropy(label_smoothing=.1) 的 loss sum 一致：5.072176557616006。
6. 有效 token 5 格，平均 1.0144353115232012；補 PAD 後 sum 與有效數都不變。使用全部 6 格當分母則為 0.8453627596026676，符合記錄。
7. 兩個 microbatch 有效目標數 4、7，兩次都用 loss_sum/11 backward，與合併 batch 的梯度最大差 1.192093e−7。batch mean 0.1/1.1、token 數2/8時，加權平均0.9。
8. Noam 原式 factor*d_model^(−1/2)*min(step^(−1/2),step*warmup^(−3/2)) 與 code 相符。d=256、factor=2、warmup=4000，step4000為0.001976423538，step16000降半為0.000988211769。
9. 手算 beam 原樹：A→EOS 為0.6×0.6=.36；B→EOS 為0.4×.95=.38。兩路輸出長度均包含EOS且都是2，寬度2會留下較高的B→EOS。此樹獨立於 Transformer 講課的三字 .216/.324 例子。
10. 小型翻譯器的 source/target/logits 為4×17、4×7、4×7×40，模型41,248參數；decode 的 EOS 起始與 target right shift 對齊。300步後train loss0.677393939、valid1.076036754與輸出欄位一致。
11. 原 untied output 分支引用未定義 output_embed_dim，實驗確實捕捉 AttributeError；啟用 tied embedding 的原設定可正常執行。
12. Adam 恢復例子同一lr下，恢復moment與只載權重得到1.0923020026與0.99999999999，呈現兩條更新路徑的差異。

未另重跑作者已通過的完整訓練。校閱以完整程式、原 class 與既有實跑輸出逐項核對；整站 UI 與其餘資料/BLEU流程由 root、learning_methods 覆核。
