# Keras 2016 獨立數值互審

狀態：**passed**。審閱者：`/root/resume_transfer_peer_rl18`。完整紀錄見同名 `-peer-numerical.json`；獨立程式為 `.qa/20261115-twentyfifth-keras2016-peer-numerical.py`。

## 實際重算範圍

以 NumPy float64 重新實作 Dense、ReLU、穩定 softmax 交叉熵與手寫矩陣反向傳播，未匯入作者程式，沒有重訓模型。

- 17 個模型（15 主模型、2 個 Notebook seed73 模型）、265 個 epoch checkpoint。
- 每個 checkpoint 的訓練／驗證 CE、accuracy、macro recall、macro F1、各類 precision／recall 與混淆矩陣；17 次最小驗證 CE 的選模及 selected/final 權重對位。
- 34 組 selected/final 權重的三個 split，合計 102 組完整 logits。
- 17 組保存的首批前向、完整梯度與 SGD 更新，共 102 個參數陣列。
- 1,738,125 個批次排列索引；各 run 的 15,525 筆更新編號、逐層梯度範數合成關係。後續更新只核對保存紀錄中的編號與範數關係，完整梯度獨立微分範圍是前述 17 組首步。
- 從官方 MNIST／Reuters 原始檔重新建立固定抽樣、詞 ID 位移、OOV、binary bag-of-words、train/validation/test 與 class counts。
- 64 個第一層驗證 activation variance、單元 38/20/55、測試 top8、正負像素貢獻，以及 [0,1] 像素盒內的最大化圖。
- 四組 1,000 點原始表徵與 40,000 個十鄰居索引。五組 t-SNE 核保存的輸入、設定與座標，不重跑座標最佳化。
- A/B 更新順序、mean/sum loss、矩陣慣例、真實 ArrayDataAdapter 配對、詞袋小例與保存計時樣本的中位數。

共 **6,743 組、46,235,329 個值**通過，零失敗。完整 logits 最大差 9.0866 × 10⁻⁶；首步梯度最大差 7.6092 × 10⁻⁸；首步 SGD 權重最大差 1.4898 × 10⁻⁸；CE 最大差 1.0811 × 10⁻⁷。差異與 float32 保存值、float64 獨立矩陣運算的精度相符，所有分類結果與各類混淆矩陣完全一致。

## 值得保留的結果

MNIST 固定亂序與每輪重新洗牌在同 seed 下，初始權重和第一步完全相同；標籤排序組的 selected test accuracy 是 49.00%、46.61%、43.00%，另兩種順序約 91.62–92.25%。seed59 排序組對數字 4 的 test recall 是零，保存結果正確。

Reuters hidden64 的三組 selected test accuracy 為 76.2244%、75.1113%、76.0908%，macro recall 為 30.5439%、25.2125%、28.9168%；不少少數類別的 recall 仍是零。Notebook seed73 五輪結果 69.2787% accuracy、13.5231% macro recall 也吻合。平均準確率與每類平均指標的差距，應保留在講義解讀中。

十鄰居同標籤比例重算為 pixels 0.7598、h1 0.8339、h2 0.8465、h3 0.8545，逐點與逐類皆相符。

## 文字定位

作者 `analysis.json` 的 t-SNE 初始化欄寫「same saved random … array」，實際 `representations.npz` 沒有單獨的 init key。來源程式確實用 seed2016 建立同一個起始陣列並逐次傳入副本；正文可寫「五張圖共用 seed2016 產生的起始座標」。模型與結果無須改動。

已完整讀取三份數值來源程式：`keras_minibatch2016.py` 223 行、`keras_minibatch2016_analysis.py` 149 行、`keras_minibatch2016_mechanisms.py` 90 行。全文、原片、來源、Notebook 文字與 native 圖審由 root 接續。
