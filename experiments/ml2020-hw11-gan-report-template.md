# HW11 GAN 報告練習頁

這份練習頁依 2020 官方投影片的小題重新整理。填完後可匯出為 report.pdf。

## 1.a 模型與訓練設定

資料來源／張數：
RGB 與像素範圍：
G 架構（通道、尺寸、kernel、stride、normalization、activation）：
D 架構：
D loss：
G loss：
Optimizer、learning rate、betas：
G/D 各更新次數：

## 1.b 至少 16 張生成圖

使用圖片：
對應 checkpoint：
固定 z 的保存位置：
推論命令：

## 2.a 第二種方法

方法：
相較第一題改動的 architecture 或 loss：
所有訓練設定：

## 2.b 至少 16 張生成圖

使用圖片：
對應 checkpoint：
固定 z：
推論命令：

## 2.c 具體比較

同一訓練量的圖片：
五官／輪廓：
髮色與姿勢變化：
重複樣貌：
訓練過程與耗時：
根據圖片觀察到的差異：

## 3.a 輸出集中的模型

G/D 結構、loss、optimizer、步數：
固定 z：
觀察時間點：

## 3.b 至少 16 張集中輸出

圖片：
指出集中出現的輪廓或特徵：
其他時間點的變化：

## 3.c 固定 optimizer 與步數的改善

保持固定的條件：
改動的方法：
同一步數的前後圖：
成功改善的具體觀察：
其他嘗試及結果：

## 執行介面

bash init.sh
bash hw11_p1.sh checkpoints/p1_g.pth image_rep/p1.png
bash hw11_p2.sh checkpoints/p2_g.pth image_rep/p2.png
bash train_p1.sh <face_dir> <checkpoint>
bash train_p2.sh <face_dir> <checkpoint>
