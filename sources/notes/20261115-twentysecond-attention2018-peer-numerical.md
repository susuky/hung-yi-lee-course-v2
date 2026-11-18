# Attention 2018 獨立數值互審

獨立核算合計 **19,997 組、36,325,999 個值、49 個保存模型**。45 個主模型與 Notebook 新 seed73 的4個模型全部納入。獨立 NumPy 前向、顯式反向與 Adam 首步，覆蓋全部保存 checkpoint、選定／最後模型的測試輸出、RNG 與資料重編碼。

原 float64 檢查有29組極小梯度的 Adam 精度旗標。獨立 functional float32 重播38個 Memory 模型後，保存梯度逐值相同，NumPy Adam 更新最大差 **5.99e-8**；原精度旗標保留於模型報告。六種機制、bAbI資料與案例另核205組21,449值，最大差 **1.94e-6**。

Task2 epoch8與epoch80的accuracy／CE不同走向、Task16 white減gray為−0.146760、Stack seed29長度32的7,579/8,192逐位答對與4/256整串答對，均與保存權重一致。Notebook四組新訓練的2,070次更新與主97,020次更新完整保留；互審沒有新增訓練。

