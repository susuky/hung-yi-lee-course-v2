# Caffe 參考單元核對包

Python 3.10 或以上，全部使用標準庫。解壓後在此資料夾執行。

## 首步更新（25 分鐘）

1. 依講義的 compact Solver 與 network 設定，手算三列的 L2 項、扣除量與更新後值（5+8 分鐘）。
2. 跑 python caffe-reference-check.py，檢查 5370 列與零資料梯度但仍變動的座標（8 分鐘）。
3. 分別跑 --without-weight-decay、--bias-lr 1，記錄受影響的 blob 與第一個反例（4 分鐘）。

compact 設定：SGD，第一步 t=0，base_lr=.01，momentum=.9，初始 history=0，weight_decay=.0005，所有 blob decay_mult=1。weight lr_mult=1、bias lr_mult=2。bias 首值為0，因此第一步 bias 的 L2 項為0。

first-update.csv 的5370列逐值轉自原講義完整表，對應保存的 compact/updates.npz。原始計算為float32，表格小數經四捨五入。核對容許扣除量絕對誤差1e-8、參數值1e-7。

## 初始化（20 分鐘）

1. 由fan_in=20、fan_out=30推導Xavier和MSRA的理論方差（4分鐘）。
2. 跑 python caffe-reference-check.py --fillers，以每組600值計算平均與母體方差（8分鐘）。
3. 比較Xavier FAN_IN/FAN_OUT的方差比與均勻邊界，說明樣本平均偏離0的來源（4分鐘）。
4. 記下七組理論值、觀測值與你的解釋（4分鐘）。

fillers.csv 包含seed=771的七組30×20原始初值，共4200格。

## 原始資料

- assets/labs/caffe_fall_2015/training/compact/solver.prototxt
- assets/labs/caffe_fall_2015/training/compact/network.prototxt
- assets/labs/caffe_fall_2015/training/compact/updates.npz
- content/lessons/caffe-training-and-deployment-2015.json
