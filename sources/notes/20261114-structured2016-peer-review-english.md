# 20261114 Structured Prediction 2016：english_deep_learning 互審

審查者：english_deep_learning  
作者：foundations_2016  
草稿：sources/notes/svm2016-20261114-structured-draft.json  
狀態：內容審查通過；來源敘述修正已確認落盤。

## 閱讀與核對範圍

完整讀過 14 節正文、20 題練習與解答、experiments/structured_prediction_2016.py，以及 experiments/output/structured-prediction-2016/results.json。

另讀官方 PDF 文字第 20、21 頁，逐張以原尺寸檢視以下畫面：

- 原片 frame-000195.webp：訓練相容性分數與 inference 的 argmax。
- 原片 frame-000690.webp：固定 x 後，P(y|x) 與 P(x,y) 的排序。
- 原片 frame-000861.webp：機率分數、0–1 範圍與 energy-based model。
- 原片 frame-001068.webp：F(x,y) = −CE(N(x),y) 的 DNN 例子。
- 自製 viterbi.webp：左側逐位置 ABA；右側前綴分數表與最終 AAA 路徑。

上述原幀的圖說與可見內容一致；Viterbi 圖的軸、分數及路徑與程式輸出相符。

## 實算與推導

- 100×100 網格、角點座標取 0 至 100 時，合法非零矩形數為 C(101,2)² = 25,502,500。
- 真值框 (10,10,50,50) 與平移框的 IoU = 0.6；與 (0,0,30,30) 的 IoU = 400/2100。
- 五句選兩句的十組摘要分數：第 1、3 句總分 7.5 勝出；第 1、2 句因重複扣 3 分，降為 4.8。
- 排序的 6 個候選全部核算；ABC 得 4.25，ACB 得 4，BAC 得 3.75，CBA 得 2.75。
- 聯合機率 0.12、0.06、0.02 除以 P(x)=0.2，得到 0.6、0.3、0.1。
- Softmax(2,1,−1) 約為 (0.7053845,0.2594965,0.0351190)，log Z 約 2.349012；整體加 100 後比例不變。
- 能量 E=−F 時，min E 與 max F 的候選一致。
- Structured hinge 的真值分數 5、對手 4.7、task loss 1，得到 0.7；唯一活躍對手時的特徵差梯度方向正確。
- one-hot 候選下，−CE = log p_k，取最大值對應最高預測機率。
- 三位置、兩標籤的 8 條路徑全數核對：相同標籤加 3 時，AAA=12，ABA=10。
- Viterbi 前綴表為 [[3,0],[6,7],[12,10]]，前驅與回溯一致，最後得到 AAA。
- 30 個位置、2 種標籤有 2³⁰ 條完整路徑；遞推需評估 29×2×2=116 個轉移候選。
- 相同標籤加分改為 1 時，AAA=8、ABA=10；模型選擇會隨序列偏好改變。
- 20 題題目、選項與解答中的運算、定義及適用條件均已核對。

## 修正與確認

原稿把官方 PDF 最後一頁寫成推薦 HMM 與 Viterbi。第 20 頁實際為 DNN，第 21 頁列出 Viterbi。作者已將正文與來源閱讀紀錄改為「官方投影片最後一頁列出 Viterbi 作為後續準備」，本輪讀回已確認。

內容與原幀審查通過，可交 root 進行正式合併與頁面檢視。
