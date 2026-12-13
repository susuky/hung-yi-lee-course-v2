# DLHLP 2020 HW3：Conv-TasNet 實跑報告

## 實驗設定

官方作業：https://docs.google.com/presentation/d/1lskmHkti5tJjRvrl03mhuh_aMwfGA4M2Heayk5hL054/edit

目前第16頁要求第1題3-1不開PIT、3-2開PIT；影片當時寫兩組都開。這裡依目前官方教材，並保存四組開關對照。

每種設定固定96訓練、16驗證、24測試完整句，依官方tr/cv/tt切分；取2-8秒錄音。訓練切2秒，驗證/測試逐句完整錄音。Seed20261114，Adam0.001，clip norm5，30epochs，CPU2threads，依最低驗證loss選checkpoint。

基準N64 L40 B32 H64 P3 X5 R1 C2 gLN noncausal ReLU mask，34122參數。原模型、loss、DataLoader與Solver未修改；CPU額外DataParallel包裝供儲存.module；匯出副本更新已移除的WAV API。

|模型|參數|最佳epoch|固定位置SI-SNRi|最佳配對SI-SNRi|交換句數/24|
|---|---:|---:|---:|---:|---:|
|dependent-fixed|34122|30|7.8277|7.8277|0|
|dependent-pit|34122|30|6.9254|6.9254|0|
|independent-fixed|34122|27|-0.4340|0.1688|11|
|independent-pit|34122|30|-6.1541|2.0191|17|
|independent-n128|45514|21|0.5674|2.5842|8|
|independent-x6|38668|21|-5.8709|2.2827|16|

## 第1題：最終回報

- 3-1: 7.827674 dB SI-SNR improvement，模型 dependent-fixed，輸出 results/3-1/separate.zip。
- 3-2: 2.019071 dB SI-SNR improvement，模型 independent-pit，輸出 results/3-2/separate.zip。

原evaluate.py印的是Average SISNR improvement：逐來源扣掉混音分數，再平均兩來源與每句。官方baseline10，本次固定預算結果如表。

## 第2題：兩個超參數

N64到128：多11392參數，encoder/decoder、輸入normalization與兩端1x1卷積跟著增大。X5到6：多一個4546參數block，dilation32，卷積路徑160ms到320ms。其他設定、資料與epochs相同。

## 第3題：PIT開關與loss

四組完整train/validation曲線在 ../../../../../assets/experiments/separation-hw3-2020/04-loss-curves.png；以原Solver每epoch的平均loss作圖。評分另列fixed/aligned，避免把輸出順序的差異放進分離品質比較。

## 第4題：解釋

固定語者的source1/source2身份穩定，固定loss可學到每個head對應哪位語者；本輪固定loss分數較高。多人資料每句的source1身份變動，PIT提供合適的整句配對；看同一模型fixed到aligned的差距，可量出排列的影響。比較不同模型時，以同一aligned口徑逐句對照。

## Bonus：作業資料外音訊

FSDDv1.0.10的Jackson/Nicolas各五個數字，每段後放80ms靜音（含最後一段），補齊長度後共用增益再混音。使用多人PIT checkpoint。先從模型輸出E與混音x求argmin_a||Ea-x||²，得到兩個增益；接著將殘差r=x-sum(Ea)各分一半，讓兩輸出相加等於混音。乾淨參考只用於評分。

- raw: SI-SNR 1.386171, SI-SNRi 1.389272 dB。
- consistent: SI-SNR 1.797218, SI-SNRi 1.800320 dB。

增益係數[-0.9838148214319931, 1.0006935874097123]。混音重建後最大逐點誤差5.55112e-17。Bonus ZIP內所有檔案再共用顯示增益1.1875，保留相對音量。

## 重跑與原始結果

Notebook: notebooks/20261114-speaker-separation-hw3-2020.ipynb

程式: experiments/separation_hw3_2020.py

完整結果: experiments/output/separation-hw3-2020/results.json

每個模型資料夾保留initial.pt、best.pth.tar、train.log、training.json、evaluation.json、test-estimates.npz、evaluate.log、separate.zip。

## 來源

- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/dlhlp/2020-spring.php
- 助教原片：https://www.youtube.com/watch?v=O5-L-rFakL0
- 官方fork：https://github.com/nobel861017/Conv-TasNet
- PIT：https://arxiv.org/abs/1607.00325
- TasNet：https://arxiv.org/abs/1711.00541
- Conv-TasNet：https://arxiv.org/abs/1809.07454
- FSDDv1.0.10（CC BY-SA4.0）：https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10
