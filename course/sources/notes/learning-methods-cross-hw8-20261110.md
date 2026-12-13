# HW8 異常偵測：數值與資料流程交叉覆核

日期：2026-11-10
覆核者：learning_methods
結論：PASS；本次範圍無待修數值或資料流程問題。

## 實際閱讀範圍

- experiments/anomaly_detection_workshop.py 全文：read_file 的 485 行，分 1–250 與 251–end 讀完。SHA256 e3560b429613d9197325b1ac7c87a095a9d654b40a124f945356bd74a5c7e7aa。
- experiments/output/anomaly-detection-workshop/checks.json 全 1,134 行：1–310、311–620、621–900、901–1134。SHA256 de6ac4518013d27a5516443dc0b7f7c131ab7496d6ba3e46de109dfc1318b5b8。
- 原始 sources/code/ml2021-hw08.ipynb cell 22 全文（FCN、CNN、VAE、loss_vae、Resnet），以及 cells 24、27、29、32、33 的前處理、訓練與推論流程。
- .qa/anomaly-detection-workshop-draft.json SHA256 2175d8c83c5e692714bba07b5e7aa9f73aaed17f2c360058eb82595f6cd4c952 的 12 節：
  normal-validation、cnn-shapes-and-parameters、average-by-images、checkpoint-and-evaluation、five-image-roc、auc-is-ranking、normal-threshold、batchnorm-mode、vae-loss-reduction、vae-sampling-at-inference、small-run-you-can-see、csv-with-original-ids。
- 本次 scope 為程式、數值、資料流與上述正文連接；原片、PDF、原幀與其餘正文由作者和 root 覆核。

## 原模型形狀與參數

直接對照原 cell 22：
- FCN：12288→128→64→12→3→12→64→128→12288；每層參數 in×out+out，加總 3,176,419。
- 四層 CNN：3×64×64→12×32×32→24×16×16→48×8×8→96×4×4，再反向放大。參數 194,955。
- 三層 ConvAE 成對移除 48→96 與 96→48；保留瓶頸 48×8×8=3,072，相對原 96×4×4=1,536。參數 47,355。
- BN 五層通道總和 12+24+48+24+12=120，每通道 scale/bias 各一，增加 240；總參數 47,595。running statistics 為 buffer，未列入可訓練參數。
- 原 VAE 共用兩層 encoder，兩個 24→48 分支，再接 48→24→12→3 decoder；參數 65,835，μ/logvar 形狀皆 B×48×8×8。
- 原 VAE 兩頭使用 ReLU，因此 μ、logvar 非負，std=exp(logvar/2)≥1。原 forward 每次抽樣，在 eval 仍會抽樣；正文兩次輸出差與 decode(μ) 的選擇吻合原碼。

## Loss 與每批平均

原 loss_vae：全部像素與 batch 的 MSE mean，加全部 latent 與 batch 的 KL sum。
取 R=(1,9)、K=(1/2,2)，B=2 得 5+2.5=7.5；同批重複一次 B=4，MSE 仍 5、KL 變 5，總值 10。
逐例 (R+βK) 後平均，β=1 時兩種 batch 都是 25/4=6.25。
正文清楚保留「像素 MSE mean、latent KL sum」的尺度選擇，未把它寫成唯一 VAE loss 單位。

140,001 張、batch10,000：14 完整批與 1 張尾批。
batch 平均的平均為 (14×.01+1)/15=.076；
逐張平均為 (140000×.01+1)/140001=.0100070714。
正文已區別 epoch 指標加權與訓練當批平均的 optimizer update。

## ROC／AUC

5 筆原分數與標記逐對重算：
- 正例最高分勝三個負例，另一正例勝兩個，共 5/6。
- ROC 依 distinct score 一起移動，端點為 (0,0) 與 (1,1)，梯形面積同為 5/6。
- 以 500000 二值化後，六組比較得到 3.5 分，AUC=7/12。
- 開根號與乘正數保留排序，乘負號得 1/6，全部同分得 1/2。
- 分批 min–max 的例子 [1,2,10,11]→[0,1,0,1]，AUC 1→1/2。
- 分數函式取每圖 SSE、MSE、L2；同尺寸時其排序相同。四像素誤差1與百像素誤差.3的 SSE/MSE 次序也吻合。

## 切分、驗證、門檻與模式

- NpyImages 保存來源列號，HWC→CHW，再做 2x/255−1；先轉 float32，避免 uint8 算術問題。
- train/normal-valid/mixed-test 分別以 seed2021/2022/2023+2024 生成，mixed test 的影像與標記使用同一 permutation 重排。
- 梯度只用 64 張 train 橫線；16 張保留橫線在 no_grad + eval 下算正常驗證 MSE並選 checkpoint。
- 32 張 mixed-test 的標記在模型選定、載入 best checkpoint、完成推論後才進入 AUC 與 TPR/FPR 計算。
- train 每 epoch 64/8=8 updates，共 20 epochs=160。
- best_model 存 model/optimizer 深拷貝、epoch、config，以及 loader generator/PyTorch RNG 狀態；載入後重建差為 0。
- validation/score helper 保存呼叫前 training 狀態，進入 eval 後以 finally 恢復；BN 的 train 夥伴依賴與 eval 固定統計相符。
- 正常驗證資料可估 FPR；加入異常標記才計 TPR 與完整 ROC/AUC。已讀到 2175d8c 版的正確文字。
- 16 筆正常驗證、95% 分位 higher 對應 14.25 向上取 index15，即最大值；嚴格 > 的經驗 FPR=0，正文明寫 1/16=6.25% 的解析度。
- 小測試正常 L2 最大16.4219418 < 門檻17.0168495 < 異常最小19.2233009，故此次 FPR0、TPR1、AUC1 一致。正文保留自建橫／直線的資料範圍。

## CSV 實際檔案核對

獨立讀取 experiments/output/anomaly-detection-workshop/mini_predictions.csv：
- 32 列，Id 依序 0–31，欄名 Id,Predicted。
- 每一個 Predicted 與 checks.json 相同原始 ID 的 score 完全相同。
- helper 把 reversed(rows) 交給 writer，writer 先檢查 ID 集合／重複／有限值，再按 expected_ids 還原。
- 來源原推論 cell 33 的 sum→sqrt 與 index_label='Id'，與正文保留 L2 連續分數一致。

## 獨立算術紀錄

.qa/lm-peer-hw8-arithmetic.py（SHA256 6a8a28c591a0be8419a74a3b2f267403bea306c8d3ab7d23c8942ad777cecd8c）使用 Fraction、來源架構算式與已保存 CSV，不 import helper，也未重跑訓練。
原 process 8c6e0a7b3a0641daa9b9601cc1f4c812，exit0，cursor818。
輸出：sources/notes/learning-methods-cross-hw8-numerics-20261110.json。
確認五種模型參數、5/6與7/12、VAE7.5/10/6.25、mini AUC1、分數區間、32列CSV全配對皆通過。
