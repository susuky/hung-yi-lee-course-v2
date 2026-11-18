# ForDeep 獨立數值互審

主要實驗與七組機制通過，共 52,605 組、131,452,007 個數值。正文、來源與 Notebook 的完整互審另記。

## 已重算的範圍

27 組獨立初始化與第一步前向、完整梯度、Adam 更新；243 個 epoch checkpoint；162 組 selected／final 的 train、validation、test 預測；27 組 probe 的逐層前向、反傳；180 次 Highway 單層 lesion；BN running buffers 與固定權重統計校準。20,304 次主更新的保存紀錄已核對數量、有限值與第一步。完整主訓練保持原檔。

七組機制用 NumPy／SciPy 從公式重算，包括 Gaussian SELU moment map、AlphaDropout、50 層隨機傳播、BN Jacobian、Highway 三項 Jacobian 與 Grid LSTM 的兩種 gate 約定。

## 浮點差異如何確認

64 位元重算原先有 45 處超出預設容差，其中 neutral Highway seed17 的 logits 最大差 0.0500112。另一份獨立程式依相同 32 位元運算順序重算，全部 243 個 checkpoint 指標、162 組 logits、27 組固定權重 train-mode、probe 統計與 dropout 隨機帶的最大差均為 0。原始差異保存在 main 報告，逐筆對應結果保存在本 JSON。

## 原論文公式

BN optimization 主文 PDF p8 的 Theorem 4.1、補充 PDF p9 的 Eq.9 把投影平方項係數印成 1/√m。從正交投影展開，係數為 1/m；獨立 m=3 反例中，原印刷式會給出負的梯度平方範數。補充 Eq.5–8 的推導可直接核回正確係數。

## 檔案

- 20261115-twentysecond-fordeep2018-peer-numerical-main.json：NumPy 主核算。
- 20261115-twentysecond-fordeep2018-peer-numerical-mechanisms.json：七組機制與論文公式。
- 20261115-twentysecond-fordeep2018-peer-numerical-precision.json：獨立 float32 精度追核。


## Notebook seed59

六組新模型獨立核算通過，4,070 組、17,305,584 個數值。含六組初始化與首步完整前向／反向／Adam、30 個 epoch checkpoint、36 組資料切分預測、六組 probe 與十組 Highway lesion。逐更新日誌共 768 筆；未重訓模型。

目前合計 56,675 組、148,757,591 個數值，未解決失敗為零。
