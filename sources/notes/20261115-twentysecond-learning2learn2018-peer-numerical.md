# Learning to Learn：獨立數值互審

通過；25,497 組、38,978,576 數值。

本報告核對固定主實驗。正文、來源、圖像與 Notebook 另依完整互審排程處理。

從保存的每一步前狀態獨立重算 NumPy 前向、CE、梯度與更新；未 import 作者程式，也未重訓。

- 183 個獨立模型：109,800 次梯度與 momentum 更新，全部 batch 抽樣、初始權重、60 步 checkpoint 與最後 train/validation/test 評估。
- 共用權重：21,600 次啟用路徑、梯度、動量與權重更新；未啟用位置逐步保持不動。600/7,200 步的 72 個子路徑評估重算。
- 搜尋：900 份決策、1,800 次 GP/EI 後驗與選點。GP 另用直接線性求解；驗證集選勝者，測試數字隨後取出。100 repeats 使用固定已訓練模型表。
- REINFORCE：3,600 次策略機率、動作、前一期 baseline、score gradient、logits 更新與期望回報。
- Rosenbrock：54 組，148,104 次已保存更新；17 組 nonfinite 結果保留。六種更新器與最後最優設定逐一核對。
- 小算例：有／無放回 random search、EI/PI/每秒改善、Swish 最小值、三種活化有限差分、四回 GP 圖、PowerSign/AddSign。

## 差異

未發現需要修改的數值。
