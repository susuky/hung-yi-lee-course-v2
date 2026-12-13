# 2020 Meta Learning 助教課：五組小實驗

這份程式把講義中的梯度、矩陣與幾何例子寫成可以重跑的計算。資料都是程式內列出的數值，執行時不下載資料集。

## 執行

解壓縮後，在此目錄執行：

~~~text
python -m pip install -r requirements.txt
python companion.py
~~~

輸出放在 outputs/：results.json 保存所有數字，gradients-and-anchor.png 比較 MAML 與 iMAML，prototype-modes.png 顯示單一類中心與多個外觀模式。

## 按講義順序讀

1. scalar_maml：support 的最佳點是 3，query 的最佳點是 2。調 alpha 與 steps，看完整梯度、一階近似及多步 query loss 如何改變。有限差分另外核對完整梯度。
2. meta_sgd：兩個參數用不同係數更新，檢查 query loss 對初始化及係數的梯度。
3. implicit_maml：直接解有近端罰則的二次問題，從最優條件算隱式梯度，並和 autograd 對照。
4. ridge_feature_gradient：特徵抽取器只有一個參數 ω；用兩種 ridge 形式求 W，再比較完整 solver 梯度與 W.detach() 的結果。
5. prototypes_and_hypotheses：先用四個點比較單中心與最近範例，再從三個明確候選規則計算 Bayes 後驗。

## 第一輪應看到的數字

| 計算 | 結果 |
|---|---|
| MAML α=0.1、一步 | φ=1.8，完整梯度 −0.12，一階 −0.2 |
| MAML α=0.4、一步 | 完整梯度 −1.32，一階 2.2 |
| Meta-SGD | Query loss 0.145，對 α 的梯度 (−1.6,−1) |
| iMAML λ=2 | φ=7/3，Jacobian=1/3，meta-gradient=1/9 |
| Ridge | Query loss 0.55435524，完整特徵梯度 0.01702230 |
| Ridge，detach W | 梯度 0.04255575 |
| 幾何 | 單中心預測 B；最近範例預測 A |
| 三個等權假說 | (1,1,0) 正類機率 2/3；補上負標籤後只剩 young |

圖的同一類 support 與中心使用同色；星號是 query。圖中座標與正文相同，可以直接算平方距離。

## 改動建議

每次只改一個量。先寫下預期改變的是適應路徑、正則拉力、特徵求解器或假說權重，再看輸出。若要換自己的資料，先保留這些小例子作為公式參照。

來源課程：陳建成助教，More about Meta Learning，2020。
- 上集：https://www.youtube.com/watch?v=QBbeIsiqw-U
- 下集：https://www.youtube.com/watch?v=w0-7BO09kdo
- 官方投影片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML2020/Meta_learning_and_more.pdf
