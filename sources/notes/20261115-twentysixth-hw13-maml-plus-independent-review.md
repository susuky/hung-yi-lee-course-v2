# HW13 meta2：Report 3 的 BatchNorm 線索

現存範例將各層 BN 的 gamma、beta 納入 inner-loop 梯度更新。這是最接近題意的程式線索；若寫 BNWB，需附上現存碼與論文 p6 的具體實作。

## BN affine adaptation

Notebook cells 10, 14（零起算）：Classifier 的四個 ConvBlock 各有一組 BatchNorm2d gamma/beta。functional_forward 從 params 取出它們；fast_weights=OrderedDict(model.named_parameters())，torch.autograd.grad 對全部 fast_weights.values() 求導，再將每項更新為 param-inner_lr*grad。

p4 批評原始 MAML 的 BN bias 不隨 inner-loop 更新；現存 Notebook 已把 affine 參數納入更新。p6 的 BNWB 建議為各步學一套 bias，Notebook 中沒有步數索引或多套獨立 BN meta-parameters。

## BNRS

Notebook cells 10, 14, 26, 28（零起算）：F.batch_norm(...,running_mean=None,running_var=None,training=True)。支援集與查詢集各次 forward 都使用當次 activation 的 batch statistics；驗證與測試的 functional_forward 仍採相同設定。

p6 BNRS 指每個 inner step 各保存 running mean/std。Notebook 沒有此狀態。nn.Module 建立的 BN buffers 並未傳入這條 functional 路徑。

## MSL

Notebook cells 14（零起算）：Query forward 與 loss 在 inner loop 結束後執行一次，未對各 inner step 的 query loss 加權。



## DA

Notebook cells 14, 26, 28（零起算）：create_graph=True 固定使用；未依 epoch 在一階與二階之間切換。



## LSLR

Notebook cells 14, 18（零起算）：inner_lr 為共享純量 0.4；沒有可學習逐層逐步 learning-rate 參數。



## Cosine annealing

Notebook cells 18, 22, 26（零起算）：Adam(meta_model.parameters(),lr=0.001)，40 epochs 訓練迴圈沒有 scheduler 或學習率改寫。



## Max pooling

Notebook cells 10（零起算）：程式註解明寫以 max pool 取代 Omniglot 原架構的 strided convolution，並直接排除它為 Report 3 tip。



## Adaptation counts

Notebook cells 18, 26, 28（零起算）：訓練呼叫採預設 inner_train_step=1；驗證與測試顯式使用 3 步。後者仍反覆更新同一組 fast_weights，而非切換獨立 BN 參數組。



## 版本判讀

本次兩份來源未提供 Report 3 標準解答、Colab 歷史快照或可比對的舊程式碼。現存碼和論文的實作對照已可確定；是否曾改版，待歷史來源出現後再判定。

## 可直接採用的講義文字

先看程式如何處理 BatchNorm：每層的 gamma、beta 都放進 fast_weights，也跟著支援集梯度更新。這讓不同適應步數使用不同的 affine 值。MAML++ p6 的 BNWB 更進一步，為每一步各自學習一套 BN 參數；這份範例採同一組參數逐步更新。它的 batch statistics 每次由當批資料重算，沒有保存逐步 running statistics。

## 閱讀範圍

29 個 Notebook cells、嵌入 MAML Algorithm 2 原圖；MAML++ PDF p3–6 全文與四張原頁。唯讀來源，未執行訓練。
