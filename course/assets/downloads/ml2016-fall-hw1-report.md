# 2016 Fall HW1｜PM2.5 實作 Report 範例

學號：________　姓名：________

## 1. Gradient Descent 的function

模型y_hat=b+Σw_jz_j，目標J=mean((y_hat-y)²)+λΣw_j²，bias不加正則。以r=y_hat-y，梯度g_b=2mean(r)，g_w=2Z^Tr/N+2λw；先算完整梯度，再同步更新θ←θ-ηg。程式使用NumPy陣列與矩陣乘法，所有參數更新自行撰寫。η取Hessian最大特徵值L的倒數。

## 2. Best method：資料、x/y與選模

2014豐原資料每月前20天，各18測項×480小時；分月切成5652組九小時輸入與下一小時PM2.5。NR轉0，其他數值保留。一至八月3768筆訓練、九至十月942筆validation、十一至十二月942筆heldout；μ/σ只fit訓練，σ採ddof=0。PM9、ALL9、WIND9、PM9²各試四個λ。WIND9把兩種風向改成sin/cos，validation 4.983224略低於ALL9 λ0的4.983519，heldout卻較高（5.927250對5.820666）。原linear入口選ALL9 λ0、2567步；best入口選WIND9 λ.01、3000步，再於全部5652筆重fit標準化並從零訓練固定步數。

## 3. 有無 regularization

固定ALL9；各列使用validation選定的保存點。

|λ|best step|train RMSE|validation RMSE|heldout RMSE|
|---|---:|---:|---:|---:|
|0.0|2567|5.926613|4.983519|5.820666|
|0.01|3000|5.983058|4.987914|5.967886|
|0.1|3000|6.612738|5.376195|6.980210|
|1.0|93|8.536699|6.554117|8.999959|

較大的λ縮小權重，本次validation誤差亦上升。

## 4. 不同 learning rate

L=66.560854；η=c/L，c取.01、.1、1、1.95、2.05。前四組位於0<η<2/L；c=2.05發散到train MSE約2.02×10^129。完整數字見同名PDF表格與output/rates.json。

## 5. 其他討論

分月切避免99筆跨月視窗。ALL9最佳步數2567後train仍下降、validation略回升。具體誤差例：11/19 17時目標9、last=38、模型28.29；11/6 16時目標23、last=26、模型36.97。官方240題保留ID順序及原始負預測。
