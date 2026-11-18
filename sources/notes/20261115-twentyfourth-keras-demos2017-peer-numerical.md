# Keras 2017 獨立數值互審

狀態：passed。審閱者：/root/resume_transfer_peer_rl18。

34個模型的保存數據已核對：30個主／追問模型與4個Notebook新seed模型，共92,040次已記錄optimizer更新。全部1,281個epoch checkpoint重新計算train／validation指標，另核對final／selected的各split、三種noise、FizzBuzz extension、HDF5保存權重與iteration。

主要比較共21,829組、502,311,345個數值。另以原執行精度核對140組、18,040,370個節點／梯度數值。所有比較已完成處理，無未解決差異。

## 手寫計算範圍

NumPy自行實作Dense前向、softmax Jacobian、類別平均MSE、先正規化再clip的機率CE、反向傳播，以及SGD／Adam第一步。33個首步與20個逐步保存的budget20追問，共53步梯度與更新直接核算。所有epoch權重、指標、批次累積統計與validation選模都重新讀算。92,040表示實驗記錄的總更新數；原保存格式沒有後續每一步的Dropout遮罩，因此該數字與53步直接梯度驗算分開列出。

## 精度對照

633單元模型的selected test第26筆有兩個logits相差5.96e−8；獨立float64與原精度Torch前向都得到原類別7。Torch全部logits逐值差0，保存的1688筆正確成立。

13層ReLU有一個約10⁻⁸的preactivation在float64與float32分別落在零的兩側。所有float32節點已獨立重建且逐值相同，再用手寫NumPy沿這個實際active set反傳，梯度全部通過。raw-pixel模型同樣逐節點重建成功。12個小算例loss純量則恰好等於獨立float64答案的float32四捨五入；機率與梯度另以float64核對。

## 小算例與Notebook

均勻十類機率的MSE梯度為CE的.02倍；完整201點梯度曲線與差分核對完成。Dropout四遮罩的期望機率為.5588607081，直接推論sigmoid(.7)為.6681877722。固定bias、只更新W的尺度算例給出255倍kernel梯度與65,025倍第一步輸出改變。

HW3兩個只建立未訓練的架構：CNN609,159、DNN608,063，差1,096（相對CNN0.179920185%）。Notebook saliency完整784維梯度、24座標有限差分，以及30步activation ascent皆通過。

seed73的FizzBuzz延伸1001–1023：100單元13/23，1000單元22/23；後者唯一錯誤為1002，從Fizz判成ordinary。主實驗三個1000單元模型各23/23。這個新seed結果已通知root與作者補入正文。

## 檔案

主報告：20261115-twentyfourth-keras-demos2017-peer-numerical.json。各模型、機制、精度對照與延伸區間的完整資料分別見主報告files欄。原模型、訓練輸出與Notebook數值均保留。
