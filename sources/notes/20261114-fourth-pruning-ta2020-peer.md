# Network Pruning 助教課：獨立同行覆核

- 覆核者：completion_docs。
- 作者：root。
- 範圍：w6gdV2_PtsE 的來源、四種通道分數、實體通道刪除、head 重估、mask 分數與訓練預算。
- 結果：通過。38 節全文、44 題與解答已讀完；38 節／44 題、30 張原片關鍵幀／6 張實算圖的數量維持。
- 獨立數值紀錄：`sources/notes/20261114-fourth-pruning-ta2020-peer-numeric.json`，2026-11-13T22:46:13+00:00，181 項通過；已核對作者更新衍生圖標示後的 Notebook 與程式。

## 來源閱讀

已讀完 `sources/transcripts/w6gdV2_PtsE.asr.json` 的 78 段，以及 150–195 秒／1130–1200 秒兩次 range recheck 的 19+23 段，`sources/text/ta2020-model-compression.json` 的 n49–83，以及三篇新來源：

| 原論文 | 已讀範圍 | 本次核對重點 |
|---|---:|---|
| FPGM，arXiv:1811.00250 | 全 10 頁 | Eq. 2–4 的連續／離散問題、剪除方向、Alg. 1 的每 epoch zeroize、最後 compact |
| Network Slimming，arXiv:1708.06519 | 全 10 頁 | L1 作用於 γ、BN 的平方根、全域 percentile、fine-tune、整層被剪空的實驗 |
| Network Trimming，arXiv:1607.03250 | 全 9 頁 | APoZ 的指示函數、93.19% 表格、CONV5-3/FC6/FC7 與多層剪除結果 |

另外讀了既有來源 Rethinking the Value of Network Pruning 的 pp.4,6,10–12、Deconstructing Lottery Tickets 的 pp.1–9，以及 Lottery Ticket 原論文的 pp.7–9，核對訓練預算、初始化、mask 分數、sign、Supermask 與 warmup。

### 原課內容與論文的對照

1. FPGM 原幀 827、slide 59 的「Choose GMs and prune others」方向與原論文相反。Eq. 4 選出候選 filters 中，到其他 filters 的歐氏距離總和最小者，Alg. 1 將它們歸零。
2. Eq. 2 的 geometric median 可位於任意向量位置；Eq. 4 把候選限制在現有 filters。多個待剪 filters 依距離總和排序；這個分數和 L1 norm 衡量的量不同。
3. FPGM 原流程在每個 epoch 更新參數後 zeroize，下一輪繼續更新全部模型參數，最後建立 compact model。Notebook 示範其分數與物理縮網路，head least-squares 是這份教材選用的可手算補償方式。
4. APoZ 的分子是輸出等於零的次數，分母是樣本數乘每張 feature map 的位置數。原口述「非零值加總」不符合 Eq. 1。CONV5-3 的 93.19% 是該層平均 APoZ。
5. Network Trimming 先剪 CONV5-3 與 FC6，再測 FC7 和相鄰層。Table 5 包含 CONV4、CONV5、FC6、FC7 的組合，原口述「只剪最後一層」應改成實際實驗範圍。
6. Network Slimming 的原流程是帶 L1 γ penalty 訓練、剪小 γ 通道、fine-tune。原論文 p.7 記載全域閾值有時會剪光整層：MNIST 改每個中間層剪 80%，multi-pass VGG 每層最多剪 50%。
7. Deconstructing Lottery Tickets 的正式論文首頁列 NeurIPS 2019；原投影片的 ICML 2019 是誤植。Figure 3/4 的陰影是 5 次實驗的最小到最大值。
8. Rethinking p.4 的 Scratch-E 保持 epochs，Scratch-B 對齊大模型訓練計算量；ImageNet 實驗把增加的 epochs 上限設為兩倍，學習率衰減時程也同步延長。
9. Rethinking pp.10–12 的小 learning rate 優勢屬於該組 CIFAR-10、SGD、unstructured pruning 實驗。θ_final 距 θ_init 較近是作者提出的可能解釋。原幀 2268 為 Table 8 的 structured filter pruning 結果。

## 數值核對

獨立程式使用 Fraction 與解析的二維 normal equations，未匯入或重跑作者腳本。四通道對最後輸出的貢獻可直接寫成：

- A：0.4 ReLU(x1+x2)。
- B：0.14 ReLU(x1)。
- C：0.42 ReLU(x1)。
- D：2.4 ReLU(x2)。

因此 C 的 γ 最小，而 C 對輸出的貢獻為 B 的三倍；直接刪除的 MSE 為 B 的九倍。B 與 C 的 feature 相差 0.03 倍，保留其中一個後可用輸出層係數精確補回另一個。

| 刪除通道 | 校準集直接 MSE | 校準集重估 head 後 MSE | probe 直接 MSE | probe 重估 head 後 MSE |
|---|---:|---:|---:|---:|
| A | 2/5 = 0.4 | 64/855 ≈ 0.0748538 | 6/5 = 1.2 | 2554/29241 ≈ 0.0873431 |
| B | 343/4000 = 0.08575 | 0 | 49/2000 = 0.0245 | 0 |
| C | 3087/4000 = 0.77175 | 0 | 441/2000 = 0.2205 | 0 |
| D | 18/5 = 3.6 | 192/125 = 1.536 | 648/25 = 25.92 | 138/25 = 5.52 |

作者的 B/C 重估殘差低於 1e-25，與精確值零一致。APoZ 校準分數為 [0.5,0.25,0.25,0.75]，probe 分數為 [0,0.5,0.5,0]。probe 全部 x2>0，D 在這批輸入每次都會激活。

FPGM 離散候選最小者為 B，距離總和 4.831056883790235。這四個點的連續 geometric median 位於 AC 與 BD 的交點 (379/190,1/190)，目標值 4.830925564196269；以三角不等式的下界 |AC|+|BD| 可獨立確認此解。正文將 B 稱為離散候選最小者最準確。

### 實體縮網路與其餘例子

- Dense 4→3→2：不含 bias 18→12；含 bias 23→16。
- 兩個 3×3 convolution：不含 bias 162→108；含 bias 167→112。
- 四通道實驗：conv、BN affine 與 head 合計 20→15 個參數；convolution MACs 每位置 12→9。
- 逐通道縮小模型與同通道遮罩模型在校準集、probe 的最大差異均小於 1e-12；實際最大值 8.88e-16。
- γ 的 L1 penalty 為 0.232，初始 data loss 為零，梯度為每個通道 0.1，SGD 一步得到 [0.39,0.69,0.01,1.19]。
- γ=0、β=2 時，BN→ReLU 仍輸出常數 2。
- large-final、magnitude-increase、movement 的保留索引分別為 [0,1]、[2,3]、[1,4]；same-sign large-final 為 [0,2]。
- ReLU 正負號實驗的 20 步梯度軌跡已對照解析解。正初值的最終 loss 約 3.32307e-5，負初值保持 loss=1。
- 未設上限的教學預算例為 Scratch-E 200 epochs／80 單位計算量、Scratch-B 500 epochs／200 單位計算量。

## Notebook 與圖片

已完整讀作者 `experiments/pruning_ta_2020.py`，並核對後續衍生圖標示的修改。Notebook 有 15 個 code cells，execution count 1–15、0 個 error outputs、6 個 figure outputs；各 cell 原始碼與作者腳本一致。主實驗使用固定 running mean=0、variance=1、eps=0 的 eval-mode BN。

原尺寸檢視的 11 張代表原幀：160、827、916、1094、1181、1575、1717、1826、1923、2182、2268 秒。原幀 916 是 BN→conv 圖，Notebook 則採 conv→BN→ReLU；正文已明說兩者的位置。1923 的 ImageNet Scratch-B 以橫線留白，保存 PDF Table 4 為 71.18%；正文已交代版本差異。

六張實算圖已逐張原尺寸檢視：filter 幾何、四法排名、APoZ feature matrix、直接刪除與 head 重估誤差、三種 mask 分數、Scratch 預算。標示與數值報告一致，圖表內容可讀。

## 作者收尾協調

作者已修正 figure 1 的 B/C 距離文案，以及 Scratch 圖的 epochs／計算量陣列，標示改用衍生值並重跑。最後一次 181 項核對確認預設數值相同，15 個 Notebook cells 與更新後的程式一致。

同行覆核直接修了獨立 JSON 的五個段落：

1. `physical-compaction` 將 `with torch.no_grad()`、三通道模型建立與 `num_batches_tracked` 複製放進程式，下一層切片寫成輸入通道維度。
2. `gamma-l1-update` 交代公式用在 γ 非零位置，並說明 γ=0 時 PyTorch 的 `abs()` 次梯度取 0。
3. `ticket-what-to-keep` 直接標明後半 mask 分數為高分保留，移除會把 APoZ 一起概括進去的前後方向比較。
4. `norm-distribution` 把大 norm 必然帶走強訊號的敘述，改成用激活與刪除誤差查看實際貢獻。
5. `four-filter-model` 把 h_A 寫成 0.04 ReLU(x1+x2)，數學相同、式子較短。另將表格裡的較小符號改為 HTML entity。

修改後的 physical-compaction 程式直接從 JSON 抽出執行，輸入形狀 [5,2,2,3]；遮罩模型與三通道模型最大差 2.22e-16，可訓練參數為 15。另以當前 PyTorch 實測 `abs(0)` 梯度為 0。紀錄：`sources/notes/20261114-fourth-pruning-ta2020-peer-code.json`。

## 最後檢查

- 38 節全文及 44 題、四選項、正解與解釋逐項核過。C/B 的九倍 MSE、零計數、mask 排名、參數量、head 重估與預算題均一致。
- Lottery Ticket p9 的權重移動較遠觀察，以及 VGG-19 的 0.1／10,000-step warmup、ResNet 的 0.03／20,000-step warmup，已對照原文。
- 27 個 KaTeX expressions 全部通過解析，0 errors。紀錄：`sources/notes/20261114-fourth-pruning-ta2020-peer-math.json`。
- 36 張圖的實際尺寸與 HTML 宣告一致，89 個連結檢查零缺漏；首圖 eager。
- 17 張表均有 caption、thead、tbody、th scope 與可鍵盤操作的捲動容器；4 個 pre 均有 tabindex=0。紀錄：`sources/notes/20261114-fourth-pruning-ta2020-peer-structure.json`。

作者稿可交由 root 併入正式講義並接續 UI 驗收。本次同行覆核修改獨立稿及自己的紀錄檔。
