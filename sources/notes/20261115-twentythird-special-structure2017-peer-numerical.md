# Highway／Grid LSTM 獨立驗算

狀態：passed。32 個保存模型、288 個 checkpoint；1582 組／3624274 個值。獨立 NumPy forward 與手寫反向傳播核對首步梯度、clip、Adam、各方向狀態、輸入導數及 128 座標中央差分。驗算不執行訓練。

最大絕對差 5.05e-10，失敗 0 組。
