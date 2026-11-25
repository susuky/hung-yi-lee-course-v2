# 機器學習的下一步：六組跟做

這份跟做對應李宏毅2019年的原課。每組都從可直接檢查的資料與函數開始，完整講義有原片畫面、手算與課後練習。

## 執行

在解壓後的資料夾開終端機：

```bash
python -m pip install numpy matplotlib
python experiments/machine_learning_next_step_2019.py
```

若用Notebook，開啟experiments/machine-learning-next-step-2019-follow-along.ipynb，選擇裝有NumPy與Matplotlib的Python核心，按順序執行。檔案內已保留本次執行的數值與六張圖。

## 六組算例

| 問題 | 做法 | 本次結果 |
| --- | --- | --- |
| 陌生輸入 | 兩中心負平方距離softmax，另算最近距離 | (100,100)最高機率約1，最近距離140.716 |
| 資料捷徑 | 十筆資料、兩條固定規則，交換一種線索 | 原本都80%；交換浮水印後80%與20% |
| 災難性遺忘 | 先完成A，再用B更新共用的一個參數 | 二十步後A損失7.949341、B約0.00008045 |
| 學共同起點 | 三個任務只適應一步，外層選起點 | 起點2；新任務2.5的一步後損失0.03125 |
| 少樣本與描述 | 平均support；人工外觀向量配對 | Prototype選第0類；屬性匹配選馬來貘 |
| 壓縮儲存 | 量密集、稀疏、二元與packed bits | 4,000,000 bytes到125,000 bytes |

## 改一個條件

六個函式各自對應一個算例。改中心或門檻時，同時讀機率與距離；改任務更新時，同時讀新舊任務損失；改壓縮表示時，把數值與位置的空間一起算。

輸出JSON位於experiments/results/machine-learning-next-step-2019/results.json。六張圖位於assets/experiments/machine-learning-next-step-2019/。包內的資料都由程式建立，重跑會重新產生這些結果。

原課：https://www.youtube.com/watch?v=XnyM3-xtxHs
官方投影片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/introduction%20(v8).pdf
