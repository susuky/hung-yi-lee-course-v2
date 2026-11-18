# ML2021 HW2 音素分類與 Hessian：完整來源閱讀紀錄

更新：2026-11-10  
講義：content/lessons/phoneme-classification-workshop.json  
官方課表項：ml2021-spring-t01-r005  
作者：official_catalog

## 官方來源

- 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- HW2 Classification，3/12–4/02，助教孟妍、李威緒、陳宣叡、施貽仁。
- 中文影片：https://www.youtube.com/watch?v=PdjXnQbu2zo ，1850.35175 秒（約 30:50）。
- 英文替代影片 ESRr-VCykBs 列在官方課表，本篇使用中文完整來源。
- PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW02/HW02.pdf
- 分類 notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW02/HW02-1.ipynb
- Hessian notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW02/HW02-2.ipynb
- 小模型 checkpoint：https://drive.google.com/file/d/1ym6G7KKNkbsqSnMmnxdQKHO1JBoF0LPR/view
- autograd-lib 原始碼：https://github.com/cybertronai/autograd-lib/blob/master/autograd_lib/autograd_lib.py

## 保存檔案與已讀範圍

| 來源 | 本機檔案 | 已讀範圍 |
|---|---|---|
| 完整影片 | sources/video/PdjXnQbu2zo.mp4 | 1920×1080，137+140，92,975,214 bytes |
| 正式本機 ASR | sources/transcripts/PdjXnQbu2zo.asr.json | 562/562 cues 全文，0.00–1844.14 秒；完整音訊輸入 1850.35175 秒 |
| 第一輪 ASR | sources/transcripts/PdjXnQbu2zo.asr-batched.json | 53/53 cues 讀完，發現提示詞重複，保留原檔供回查 |
| PDF | sources/pdf/ml2021-hw02.pdf | 29/29 頁，920,411 bytes |
| PDF 文字 | sources/text/ml2021-hw02.json | 29 頁全部讀完 |
| PDF 圖 | assets/slides/ml2021-hw02/page-001.webp 至 page-029.webp | 已全文讀 PDF；重點圖另作全尺寸核對 |
| 分類原程式 | sources/code/ml2021-hw02-1.ipynb | 32/32 cells，0–31；保存輸出及 20 epoch 訓練紀錄全讀 |
| 分類文字 | sources/code/ml2021-hw02-1-source.txt | 297/297 行 |
| Hessian 原程式 | sources/code/ml2021-hw02-2.ipynb | 26/26 cells，0–25；保存輸出和數學推導全讀 |
| Hessian 文字 | sources/code/ml2021-hw02-2-source.txt | 266/266 行 |
| autograd-lib | sources/code/autograd-lib-hw02-reference.py | 176/176 行；LeastSquares 和 backward_hessian 全讀 |
| 官方小資料 | sources/data/ml2021-hw02-hessian-data.pth | 34,461 bytes，10 組 checkpoint，實跑 key=0 六筆資料 |

### ASR 重讀

第一輪為 faster-whisper small / int8 / CPU / threads=2 / batch=8 / VAD。初始提示詞過長，部分長段反覆產生提示中的術語。53 段全部讀完後，改用非 batch 模式處理同一份完整音訊。

正式重讀使用 faster-whisper small、int8、CPU threads=2、beam_size=5、language=zh、initial_prompt=None、condition_on_previous_text=False、vad_filter=False。完整處理 1850.35175 秒，不沿用前段文字提示，耗時 415.9 秒。process 0370851d93124bcb9d79350371e47030，exit 0，輸出已讀完。

全文分三次核讀：

- cues 1–200：00:00–10:15.04，分類任務、MFCC、上下文、資料、baseline、繳交與 Hessian 定義。
- cues 201–400：10:15.04–20:04，門檻、Colab／學號、原作業規則、Q&A、資料載入、切分與模型。
- cues 401–562：20:04–30:44.14，訓練與 checkpoint、CSV、Kaggle 一輪示範、Hessian 函式、COOL 作答與片尾問答。

尾段內容：1776–1807 秒詢問答案能否再改，助教回答截止前可重交；1834–1844 秒確認有無問題與謝謝助教。全片非 VAD 重讀已包含這些低音量語句。早先 .qa/hw2-tail-audio-levels.json 的 1780–1850 秒音量檢查用於發現第一輪漏掉的尾段。

ASR 英文術語和簡繁混用保留在原始轉錄，正文對照 PDF／原碼改寫為繁中。常見錯讀如 phoneme→封印、Hessian→Hashman、Kaggle→Coggle、epoch→Apple、Colab→口罩，均以官方文字核對。本文不把這些音譯誤字當作專有名詞。

## PDF 的完整脈絡

- 1–3：作業分兩部分，分類 8 分、Hessian 2 分。
- 4–9：phoneme／逐音框分類、25 ms 視窗與 10 ms 位移、MFCC 圖、前後各五框、429 維、TIMIT 三檔案、0–38 類別對照。
- 10–12：模型與訓練調整建議；simple baseline 0.68334、strong baseline 0.76023（第 12 頁圖已全尺寸核對）。
- 13–17：bonus、Kaggle／COOL、CSV、ZIP 與報告。現行 PDF 的日期為 2021/04/02 23:59（UTC+8），程式截止 04/04 23:59。
- 18–24：sinc 小模型、gradient norm、minimum ratio、1e-3／0.5 三分支、學號／Colab 與範例輸出。
- 25–29：第二部分評分、COOL 作答、期限、作業規則與聯絡方式。

版本與示範差異：

1. 原片 07:10 的早期投影片寫 04/02 11:59，現行 PDF 第 14 頁寫 23:59。正文保留圖，圖說清楚交代版本。
2. 影片 21:12 之後為節省現場等待，把 epoch 從 20 改成 1；24:30 Kaggle 畫面是這個一輪模型的分數。
3. HW02-1 保存的 20 epoch 訓練紀錄屬官方 notebook 的既有輸出，未說成這次完整 TIMIT 重訓。
4. 片尾 COOL 選 saddle 的動作是「例如說我要選」的介面示範。前面的 gradient norm 約 0.0722，依原規則對應 none of the above。
5. 原片與 notebook 保存的 minimum ratio 小數有差異，正文用 gradient norm 判定該示範分支，並以實際 dtype 實驗解釋近零特徵值計數。

## 分類 notebook 的逐段核對

- 0–6：入口、資料下載與 np.load。保存輸出 train=(1229932,429)，test=(451552,429)。
- 7–14：Dataset、前 80%／後 20% 切分、DataLoader、清理大陣列。VAL_RATIO=0 可在選好設定後重訓全資料。
- 15–17：Classifier，429→1024→512→128→39，前三層 Sigmoid，最後 raw logits。
- 18–23：device、seed=0、20 epochs、Adam、learning rate=1e-4。
- 24：完整訓練／驗證。accuracy 是總答對／總樣本；loss 是 batch mean 的平均。驗證最佳時存 checkpoint；無驗證時存最後一輪。
- 25–31：讀回模型、test shuffle=False、eval／no_grad、argmax、Id,Class，Id 從 0 開始。

原版 np.int 在本機 NumPy 2.5.4 實際觸發 AttributeError；教學改為 np.int64／torch.long。資料版型保留 429 維，每列標籤指向 11 框的中央索引 5。

原資料入口 Google Drive ID 1HPkcmQmFGu-3OknddKIa5dNDsR05lIQR 回 HTTP 404，來源取得嘗試保存在 sources/notes/catalog-phoneme-mini-data-acquisition.json。影片 17:41–17:54 明確提供 Kaggle 下載作為替代入口。沒有下載完整大型資料集。

CPU 分類測試採固定種子的 64×429 小陣列和 0–38 標籤，用來核對 shapes／更新／指標／CSV。實際 TIMIT 的歷年資料規模與曲線另取自原 notebook 保存輸出。

## Hessian notebook 與 autograd-lib

- HW02-2 cell 11：MathRegressor，Linear(1,128)→ReLU→Linear(128,1)，含 bias 共 385 個參數。
- cell 18：mean MSE backward，取兩個 Linear weight.grad 的範數，再平均；不含 bias。
- cell 20：A 為 activation，B 為由模型 output 反傳到該層的值；BA 是逐筆權重 Jacobian，第二個 einsum 加總外積。
- cell 21：LeastSquares backward_hessian；每層 flatten 成 128×128，symeig 後數 eigenvalue>0，再平均兩層比例。
- cell 22：原推導使用 Gauss–Newton 近似；B 的正文敘述依實作解釋為 output 反傳值。
- cell 25：重設 activations／hess 後計算並印出結果。

autograd-lib 的 backward_hessian docstring 明載 Gauss–Newton approximation；LeastSquares 對 output 反傳基底。此模型 output 維度為 1，只會做一次該回呼。六筆資料形成兩個 J_l^T J_l，每個 J_l 是 6×128，所以 rank≤6。key=0 實際 rank 為 1、2。

MSE 完整 Hessian 為 (2/n)[J^T J + Σ r_i Hessian(f_i)]。原作業只取每層 weight 區塊、省 2/n、跨層及 bias 區塊。固定 ReLU 區域內，輸出對任一單層 weight 為仿射函數，該層對角 weight block 的二階 residual 項為零；跨層 residual 項仍可產生負曲率。

math_lessons 已全文讀 266 行 notebook 文字、176 行 autograd-lib、373 行實驗，並覆核 Hessian 六節與題 7–12。唯一措辭修正「線性」→「仿射（一次）」已套用；公式與數值通過。

## 真實原幀

來源：sources/video/PdjXnQbu2zo.mp4  
索引：sources/frames/PdjXnQbu2zo.json  
候選共 59 張。依教學用途採 23 張，每張均打開全尺寸查看；正文可以點圖放大，圖說連到原片秒數。

| 秒數 | 正文用途 |
|---|---|
| 70 | machine 的逐音框標籤 |
| 110 | 25 ms window／10 ms hop |
| 150 | MFCC 流程 |
| 230 | 11×39、中央標籤與 flatten |
| 270 | 三個資料檔與類別 |
| 430 | Id,Class 與早期期限版本 |
| 550 | 極小／極大／鞍點曲面 |
| 590 | sinc、checkpoint、資料與 loss |
| 630 | gradient norm 與 minimum ratio |
| 670 | 三分支與邊界 |
| 1125 | Dataset 與 np.int |
| 1150 | 80/20 切分及 DataLoader |
| 1195 | 原 Classifier 架構 |
| 1230 | epochs／optimizer／lr |
| 1270 | forward／backward／step |
| 1390 | 有驗證存最佳、無驗證存最後 |
| 1400 | 推論序列與 CSV |
| 1470 | 一個 epoch 的 Kaggle 示範 |
| 1590 | 學號 key、checkpoint 與資料 |
| 1605 | 各 weight gradient norm 取平均 |
| 1630 | BA 與兩個 einsum |
| 1670 | eigenvalues>0 與兩層平均 |
| 1710 | gradient norm 約 0.0722 的原示範輸出 |

1210 秒畫面偏向 device／seed，未採作完整架構圖；1410 秒被儲存對話框遮住，改採 1400 秒乾淨畫面。

## CPU 實跑

命令：

    .qa\torch-env\Scripts\python.exe experiments/phoneme_classification_workshop.py --threads 2

環境：PyTorch 2.15.0+cpu，NumPy 2.5.4，threads=2。  
程序 758325fe953b4d7d856409d85593d9f1，exit 0，輸出已讀完。  
程式：experiments/phoneme_classification_workshop.py  
結果：experiments/output/phoneme-classification-workshop/checks.json  
範例 CSV：experiments/output/phoneme-classification-workshop/prediction-mini.csv

- 64 筆固定種子輸入，51 train、13 validation、8 test。
- 中央框連號檢查：reshape(1,11,39) 的索引 5 是 195–233。
- 相鄰 toy 視窗共享 10 框。
- 官方 MLP 1,035,815 個參數，(2,429)→(2,39)。
- 51 筆、batch 16，共 4 次更新；第一層權重最大改變 0.0004009381。
- validation 兩批 8、5，用 reduction=sum 後除總筆數；1、1、10 反例得到 4.0，batch mean 平均為 5.5。
- checkpoint 讀回 logits 最大差 0。
- CSV 8 列，Id 0–7，類別範圍與預測順序通過。
- evaluate／predict 使用 @torch.no_grad()。
- 原 np.int 實際報 AttributeError；原 torch.symeig 實際報 removed；eigvalsh 小矩陣得到 −1、1。

官方 key=0：

| 統計 | float32 | float64 |
|---|---:|---:|
| 兩層權重 norm 平均 | 0.0009449157514609396 | 0.0009449903894515593 |
| 全參數梯度 norm | 0.0018381427507847548 | 0.0018382733543099623 |
| 第一層 eigenvalue>0 個數 | 60 | 60 |
| 第二層 eigenvalue>0 個數 | 67 | 62 |
| 兩層 minimum ratio 平均 | 0.49609375 | 0.4765625 |
| 原規則選項 | saddle | saddle |

相對容差 eps×128×max|λ| 後，兩種 dtype 都是第一層 1 正／127 近零／0 負，第二層 2 正／126 近零／0 負。沒有聲稱本例 dtype 導致選項翻轉。

反例實跑：

- L=(ab−1)² 在原點：gradient=[0,0]，完整 Hessian=[[0,−2],[−2,0]]，eigenvalues=[−2,2]，Gauss–Newton=0。位移(.1,.1) loss=.9801，(.1,−.1) loss=1.0201。
- L=a² 在原點：eigenvalues=[0,2]，原 ratio=.5，但沿 b 軸是平坦全域最小。
- diag(1,0,0,0) 加極小正負擾動，嚴格正比例 .25→.75；1e-8 容差下均為一正三近零。
- g=.001 走 none；g=.000999 且 ratio=.5 走 saddle；ratio=.500001 走 minlike。

## 交叉審閱與整合

- math_lessons：Hessian 原始碼、實驗、六節正文、題 7–12 已通過；仿射措辭已修正。
- root：18 節正文、12 題已全文覆讀通過；記憶體／切分、validation 加權、官方 key=0、Gram 區塊與完整 Hessian、原判定邊界均通過。
- learning_methods：分類前四節與指定六節、原 notebook 全部 code cells／20 輪輸出、四個 helper 已覆核通過。紀錄 .qa/learning-methods-hw2-data-review-20261110.json。
- 正式來源取得與 catalog patch：sources/notes/catalog-phoneme-classification-acquisition.json、sources/notes/catalog-phoneme-classification-integration.json。
- production：sources/production/catalog-phoneme-classification.json，影片 PdjXnQbu2zo 與課表項 ml2021-spring-t01-r005 均 complete／reviewed。講義 status=ready，routes 包含 foundations、train-small-model、speech。

結構稽核：.qa/hw2-compression-reference-math-audit.json，HW2 36 個 KaTeX 公式通過；站內連結、圖片與來源路徑、控制字元、HTML 解析前後公式保留皆無問題。四篇合併紀錄 .qa/hw2-compression-meta-reference-math-audit.json 亦通過。
