# HW15 Meta-learning：獨立數學與實作覆核

日期：2026-11-10；覆核者：math_lessons。指定範圍結論：PASS。

## 固定版本與實際閱讀

- experiments/meta_learning_workshop.py：624 行全文已讀；SHA aad765f19fb1fec5aec7091b405431519aa71c380f98dfe22940e7a9cc0546c8。
- experiments/output/meta-learning-workshop/checks.json：SHA d36f94643f54a53204a6d498da6c4845b599c18fd310aeffd4636b1ab53f9d3e；原檔 14,666 行，67 個作者檢查通過。此次取讀 environment/data/scalar_gradients/model/batchnorm/protocol/checkpoint、五個 arms 的完整更新歷史和所有評估、adaptation 與檢查清單。
- 原結果的 35 組評估共 700 筆 episode 紀錄，逐筆提取 query 數、由 labels/predictions 重算的正確數及每題 CE；再獨立重算全部組合結果。解析輸入存 .qa/math-hw15-review-core.json 與 .qa/math-hw15-review-training.json，兩份均保存原結果 SHA。
- 草稿 .qa/meta-learning-workshop-draft.json：本次讀取版本 acd9b1327857303e50dfdf6e2a32cce9bacc5823483eb18cd6a98a0ef18a4603。完整讀取 scalar-maml、fomaml-identity-path、anil-head-only、functional-batchnorm、query-group-changes-logits、fixed-small-protocol、three-method-results、class-pool-report、inner-steps-report、resume-with-adam 共 10 節。
- 本次 peer 的圖片與其餘正文由 root 接續整體覆核；此紀錄涵蓋上述指定數學／程式／保存結果。

## 238 項獨立計算

記錄：.qa/math-meta-learning-workshop-independent-review-20261110.json，SHA 692fedca0d4c5b9f9560b6a1267eb37d3e95fb556e93c6da3773d51d6e97e575。全部通過，最大絕對差 4.440892098500626e−16。JavaScript 使用閉式算式、原始 logits 相減與保存逐 episode 紀錄的直接加總。

### MAML、FOMAML、ANIL

support loss = .5(θ−1)²，α=.4，θ=0，n 步後 θₙ=1−.6ⁿ。query loss=.5(θₙ−2)²：

| 步數 | 快權重 | query loss | MAML 起點梯度 | FOMAML 起點梯度 |
| --- | --- | --- | --- | --- |
| 1 | .4 | 1.28 | −.96 | −1.6 |
| 2 | .64 | .9248 | −.4896 | −1.36 |

完整 MAML 的鏈式因子為 .6ⁿ；FOMAML 省略內層梯度的 Hessian 路徑，仍保留每個 value 的直接 identity 路徑。adapt 的 create_graph 條件與 weights 更新符合這個結構。評估用 track_outer=False 時，複製並 detach 快權重是正確的記憶體策略；torch.enable_grad 保留 support 適應所需的梯度。evaluate 保存並恢復 model mode，functional 路徑沒有改動 base state。

ANIL 內層僅更新 logits 參數，create_graph=True 保留 head 更新對特徵層的依賴。以 u=1,w=2、support target1、query target0、α=.1 計：
w′=1.9，∂w′/∂u=−.3，∂w′/∂w=.9，
∂L_Q/∂u=1.9×(1.9−.3)=3.04，
∂L_Q/∂w=1.9×.9=1.71。
與儲存結果逐項一致。

程式從 2021 Notebook AST 載入 HiddenAnswer 三法，保存的三個 source／reference query loss 完全相同，全部參數外層梯度最大差皆 0；相關載入、拼接、平均與 backward 程式已逐行閱讀。

### Conv4 與 BatchNorm

Conv4 四次 pooling 的空間大小為 14、7、3、1；body 111,936 個參數，head 64×5+5=325，合計 112,261。所有形狀與數量獨立算出並核對。

functional_forward 將 running_mean/running_var 傳 None 並固定 training=True，因此每次使用本批 channel/spatial 統計，module 的 train/eval mode 不參與此分支。buffer 不被更新，普通 module 的 train forward 則會增加四個 BN counter。以上程式行為與保存的 0 差值／[1,1,1,1] counter 一致。

直接從三組保存 logits 相減，單張 query 相對原五張組的最大差為 .18206286430358887；加四張零圖為 1.8427350521087646，與正文一致。同組排列與跨 task 混合的定義也逐行核對。本文把原設定明確寫成每 task 的 query batch 使用無標籤統計，和只用 support 標籤更新參數相互銜接。

### 固定預算、選 checkpoint 與 heldout

五組主要訓練各 20 outer updates、每次 4 episodes；每組 80 episodes、400 support／400 query 呈現。三方法主比較共用相同 40 類 episode plan；5／10 類池對照共用初始化、更新預算及 validation plan。五組主要訓練合計 100 updates、400 episodes。

以保存的四次 validation CE 獨立取 argmin，選中的 update 依序是 MAML20、FOMAML20、ANIL15、pool5=20、pool10=20。ANIL update5 的 accuracy=.59，但 CE=1.2311630726；update15 的 accuracy=.52、CE=1.1133446574，依 CE 選15正確。

main 在 train_arm 選完並載入 best model 後，才用 heldout 做每方法一次評估。heldout 三法各100個 query，42／47／59正確。0／1／3／5 inner-step 比較全用同一選定 checkpoint 與 validation episodes，沒有把這輪比較重新帶入已報告的 heldout 結果。

35 組評估（20 次 checkpoint validation、3 次 heldout、12 個 adaptation 條件）的 CE、correct、accuracy、query 數與 episode 數全部從保存逐題紀錄重算通過。五組100次更新歷史的 accuracy／分母及訓練預算亦一致。

## Adam 保存狀態的獨立公式核算

腳本：.qa/math_hw15_adam_state_review.py，SHA 35291e7c1e67fd6bccc6dc3c397178b704d56728fb166c2ad526ed9969b07ea1。
結果：.qa/math-hw15-adam-state-review.json，SHA 1024a91bd2f7a05bf9f89db21b9a309f44bbd9d3420e27793555d58b0d35b496。
process 37a011103a1d456b9f5f66f41674f717，exit0，cursor272 已讀完。

使用 weights_only=True 讀 resume-at-update20.pt（SHA 45ff05f300d1743c3179657d1ddcf87fd81dc9d1b7bffc746e721f928aca6566）。18 組參數的 Adam step 全是20，moment 皆有限、二階 moment 非負；總參數112261。plan offset=80，下一批是 episode80–83，method=fomaml，inner step1／lr.4，outer lr.001，betas(.9,.999)、eps1e−8。

獨立依 FOMAML support 更新建立下一批 query loss 與梯度，再在 float64 計算：
m₂₁=.9m₂₀+.1g、v₂₁=.999v₂₀+.001g²，
m̂₂₁=m₂₁/(1−.9²¹)、v̂₂₁=v₂₁/(1−.999²¹)，
θ_new=θ−.001 m̂₂₁/(sqrt(v̂₂₁)+1e−8)。
fresh Adam 的第一步則用 θ−.001g/(|g|+1e−8)。

下一批 loss=1.2846012115478516，與原結果精確相同。閉式續用／重置 Adam 的參數最大差 .001794639680857555；原 float32 實跑 .0017946395091712475，兩者差 1.7168631e−10。最大差落於 conv2.0.weight。此核算只從保存狀態計算固定下一批梯度與更新量，沒有呼叫 optimizer.step。

原 checkpoint_check 的 save-before-step、模型與 optimizer state 的載入、RNG 回復、同一 next batch、同一方法及初始權重的條件均完整。evaluate 也保留 base state，因此 validation 不會悄悄改掉續訓權重。

## 文字精確化

已建議 fixed-small-protocol 把「整支程式共完成100次outer update」寫成「五組主要訓練共完成100次outer update」。100／400 是五組主比較的正確預算；checkpoint 與 source 對照另有驗證更新。其他指定段落的數字、公式與條件均通過。


### 文字修訂收訖
作者已將該句改為「五組主要訓練共完成 100 次 outer update、400 個訓練 episode」。2026-11-10 重新讀取該段全文，固定草稿 SHA 0bce79b804541337ae437960f690ea790e96fa017be3b850d7566c6b8b1a4133。文字修訂通過；本次指定範圍無待修項。
