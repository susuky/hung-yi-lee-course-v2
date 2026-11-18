# 進階強化學習 TA 2020：Meta-learning 與先驗策略來源互審

狀態：**passed**。審查者：`/root/resume_sequence_labeling18`。

完整閱讀 9 篇論文 142 頁，以及 Meta-Gradient 官方獨立附錄 7 頁，共 **149 頁**；逐項對照正文第 31–50 節與同號練習。另以原尺寸檢視 **23 張關鍵論文頁與 1 張原片影格**。閱讀頁次、方法條件、數字與圖表觀察記於同名前綴的 `peer-meta-sources-reading.json`。

## 已完成修正

- **DeepMimic 第47節**：消融數值來源改為 PDF 第12頁 Table 5／Figure 11，並引用第13頁 §10.4 的評估細節。後空翻 RSI+ET、僅ET、僅RSI 的數值為 .791、.730、.379。消融評估從固定狀態開始並關閉 ET；多數表格統計來自一次訓練。第17頁 Figure12 的三 seed 說明限定後空翻與跑步的單技能學習曲線。保留整合代理新增的動作分鏡與 Simulation／Reference 解說。
- **KL先驗第43–45節與 sources**：將誤植的 Tirumala／Behavior Priors 題名修為 Galashov 等，*Information Asymmetry in KL-Regularized RL*，ICLR 2019。原URL 1905.01240、公式、資訊限制與實驗內容均對應這份25頁論文。
- **Meta-Gradient附錄**：從NeurIPS官方補充檔取得7頁PDF（印刷頁13–19），讀完Algorithm1、Table2、V-trace／自動微分／資料重用、額外基準與57遊戲完整圖組。來源統計保留 **21篇論文475頁＋1份附錄7頁＝22份PDF482頁**。

以上內容已同步現有正式稿、草稿及part5；KL題名同步author-content-patch。Notebook的原連結標籤是「原文」，內容與輸出保持一致。

## 核對的關鍵內容

| 原文 | 全文頁數 | 對照結果 |
|---|---:|---|
| Duan等，RL² | 14 | 同一trial跨episode保留hidden、新trial重設；GRU輸入與outer TRPO；測試保持網路權重。 |
| Wang等，Learning to Reinforcement Learn | 17 | 過去動作／獎勵作RNN輸入；資訊手臂0.1–1編碼最佳臂，五步決策；Harlow與導航內容。 |
| Finn等，MAML | 13 | 經θ′對θ求外梯度；更新後重新採樣RL軌跡；REINFORCE內更新與TRPO外更新；一階近似保留適應後梯度。 |
| Xu等，Meta-Gradient RL | 12＋7附錄 | 固定外層評分參數；η作policy/value輸入；183%、211.9%、267.9%的conditioning比較；兩批軌跡交換角色。 |
| Houthooft等，EPG | 18 | temporal-conv學習損失、內層梯度、外層ES；PPO引導衰減；可推知任務才省略測試reward；超過訓練horizon的失敗與修正。 |
| Gupta等，MAESN | 11 | 每episode一個z；內層更新μ、σ，實驗省略θ內更新；pre-update KL；dense訓練、稀疏測試；各參數可學步長。 |
| Galashov等，Information Asymmetry in KL-Regularized RL | 25 | KL方向π∥π0；限制default資訊後蒸餾共同行為；稀疏獎勵複雜walker提升、dense/simple改善有限；附錄A–E完整。 |
| Merel等，NPMP | 14 | 2,707個專家／2–6秒片段、K=5、AR(1) α=.95；LFPC單技能資料效率；失敗子集43%→78%；高層每步控制latent。 |
| Peng等，DeepMimic | 18 | 30Hz policy輸出PD target、1.2kHz模擬；RSI與ET；Table5及Figure11/12適用範圍。 |

本報告負責這組原論文來源與相應正文。全片、全部正文圖、Notebook數值及其餘原文的獨立互審由其他已分派報告記錄。
