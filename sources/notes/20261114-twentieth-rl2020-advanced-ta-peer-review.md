# 強化學習進階助教補充：交叉閱讀完成

80節正文、80題、207段全片轉錄、89張正文圖與49格Notebook均已完整讀取。20張Notebook圖已逐張看過。

21篇論文共475頁，另加Meta-gradient獨立附錄7頁；22份PDF共482頁由三路分工讀完，75張關鍵原頁另做原尺寸核對。

## 數值核對

獨立重算1222組、54,946,686個值：動態模型、模型預測控制、GRU記憶、REINFORCE／Adam、MAML、λ-return、KL與多代理實驗。Bayes baseline已用整數證據處理平手，重跑結果與Notebook相符。

## 已修正

- 整數證據更新修正 Bayes baseline 浮點平手機制，重算輸出並保留實際 Notebook execution_count。
- Rubik 明列 PhaseSpace 指尖、視覺方塊姿態、Giiker／視覺旋轉角與 critic 專用關節角；I/N/O/A 是面向。
- Hide-and-seek 批次單位、19.8h 與轉移結果；Social Influence 同時刻與 MOA 下一時刻；AlphaStar winning replays。
- MuZero／AlphaGo Zero／Dreamer／rlpyt 引用頁碼與版本；Dreamer（2020，arXiv v3）名稱。
- DeepMimic 新增6張起身與失敗分鏡；Table5/Figure11頁碼、固定初始狀態、關閉ET的評估、Figure12三seed限定。
- KL prior 原文題名與作者修正為 Galashov 等 Information Asymmetry in KL-Regularized RL；Meta-gradient 官方7頁附錄加入來源。

詳細記錄見同名JSON以及root、model/scale、meta/prior三份互審記錄。
