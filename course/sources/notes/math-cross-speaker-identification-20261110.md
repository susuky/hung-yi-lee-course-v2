# HW4 語者辨識：數學與程式交叉校閱

日期：2026-11-10  
校閱者：math_lessons  
結論：19 節講義全文、12 題選項與解析、21 張採用原幀與圖說、官方 notebook、作者程式與數值全部覆核通過。

講義：content/lessons/speaker-identification-workshop.json。最後 ready SHA-256：1cf917241f57dae8537aeeff1246758a863295bf466442b6492f86236eed6306。全文初讀版本為 0a7821dba142158bad7b98adaff59bf485193e7710c5c48ba1d9844ab56b5ecf；修訂段落逐次重新讀取，最後的 mel/AM 段與 ready 狀態已實讀。

## 已讀來源

- sources/code/ml2021-hw04-source.txt：596 行全文，含全部 23 cells。SHA-256 86b80ec602b5305552323bee7cc40e761dc9e97fc12464bd009a7c523ce08736。
- experiments/speaker_identification_workshop.py：437 行全文。SHA-256 e90dc161162437b91268b3236547352ecc0ee4f936fa6bde47c5d18f00660c60。
- experiments/output/speaker-identification-workshop/checks.json：206 行全文。SHA-256 29cddf4aea383accbd26655746cb7d22a5f6a9321ca67bac7893383619c87455。
- sources/text/ml2021-hw04.json：26 頁文字全文。SHA-256 8b8ad3da53f9aebc3d81c8a56acca2c4e576747a0107e8ee6a8062e0b682fa75。
- assets/slides/ml2021-hw04/page-022.webp、023、024：三張原尺寸逐張查看，涵蓋 attentive pooling、Conformer、AM-softmax。

## 形狀與參數

原模型先把 (B,T,40) 投影為 (B,T,80)，再轉置為 (T,B,80) 送一個 TransformerEncoderLayer，轉回後沿時間平均為 (B,80)，最後兩個 Linear 80→80→600 產生 (B,600) logits。labels 為 (B,) 的 int64，與 CrossEntropyLoss 對齊。

獨立逐層加總：

- Q/K/V + output 投影：3×80²+3×80+80²+80=25,920。
- FFN：80×256+256+256×80+80=41,296。
- 兩個 LayerNorm：2×2×80=320。
- 前投影：40×80+80=3,280。
- 分類頭：80²+80+80×600+600=55,080。
- 合計 125,896，與實跑一致。

d_model=80 時，nhead=2 的每頭維度 40、nhead=1 的每頭維度 80。所有投影矩陣形狀維持，兩者參數量一致。每個 QKᵀ 或 AV 乘法的主要量級 hT²(80/h)=80T²；score 矩陣與 softmax 的頭數從 2 降為 1。

原 Classifier 的 dropout 參數未傳入 encoder；Classifier(dropout=0) 實際 encoder dropout=.1。修正版本已傳入，實際值為 0。

## Padding 與順序

作者採官方真實 (96,40) 音訊和一份 584-frame 音訊裁成 128 frames 進行對照；相同權重、eval 模式。前者單獨與加入後者 batch 的最大 logit 差：

- 無遮罩、raw mean：.22346274554729462。
- key-padding mask、raw mean：.11491715162992477。
- key-padding mask、masked mean：1.1920928955078125e−7。

key-padding mask 在每個有效 query 的 attention softmax 排除補齊位置的 key/value。補齊位置作為 query 仍會產生輸出，所以時間平均另外用 valid mask，分母為各自真實長度。程式檢查每句長度正整數且不超過 padded T；所有輸入至少一個有效 frame。

無位置編碼、相同逐位置 FFN/LayerNorm、eval 關閉 dropout 時，encoder 對輸入 frame permutation 等變，再接 mean pooling 便不變。實驗單句換序後最大 logit 差 5.960464477539063e−8。

預設 segment_len=128 下，官方 metadata 69,438 句中僅 1 句短於 128；此對照採該 96-frame 句，來源範圍已具體定位。

## 池化、AM-softmax、學習率

attentive pooling 在補齊分數填 −∞，沿時間 softmax。有效權重和為 1，padding 權重 0。toy scores (0,log3,−∞) 給 (.25,.75,0)，對 frames (1,0)、(3,2)、(100,100) 得 pooled (2.5,1.5)。

AM-softmax 將 embedding 與每個 class weight normalize，只在訓練時對 target cosine 扣 margin，再乘 scale。cosine .8/.6、s=10、m=.3 給原 logits (8,6)、margin logits (5,6)。兩個 CE 可獨立寫為 log(1+exp(−2))=.1269280110 和 log(1+exp(1))=1.3132616875，與 float32 實跑相符。推論未提供 targets，使用未扣 target margin 的 normalized logits。

warmup=1000、total=70000、base lr=.001：LambdaLR 初始 step 0 給 lr=0，所以第一次 optimizer.step 權重不變，接著 scheduler.step 給 1e−6。999/1000/35000/70000 次 scheduler step 的 lr 分別為 .000999、.001、.0005113815989280528、0。35000 並非 warmup 後 cosine 區間的正中點。

## 驗證、checkpoint 與輸出

原 random_split 的 subsets 共用帶隨機裁切的 Dataset。作者分開建立 random training 與 center validation，584-frame 句的中心起點為 (584−128)/2=228，重讀兩次相同；原來源的三次隨機起點為 428、206、439。

種子 2021 的 69,438 句切分為 62,494/6,944。6,944 可整除原 batch 32；batch 64 時 drop_last 會留下 32 句。修正版 validation 按樣本加權，losses (1,1,10) 的正確平均為 4，batch sizes 2/1 若直接平均兩個 batch means 則為 5.5。

state_dict 淺參照在一步更新後漂移 .0134158507；deepcopy 快照漂移 0。作者已用程式具體呈現此差異。

predict 保存並恢復 model.training，使用 eval/no_grad。CSV 依檔名重排至 expected_paths，拒絕重複／遺漏路徑，透過 id2speaker 回到 speaker ID。來源 inference 的 batch=1 可直接 stack；新 helper 用 lengths 與雙 mask 支援混合長度批次。

mini_train 與 mini_valid_same_two_examples 都是同兩個官方樣本，實驗完成 forward/backward/validation/CSV 流程。數值校閱通過；實際講義的公式、程式接法與圖說也已逐一對照完成。


## 採用原幀與圖說

下列 21 幀全部已以原尺寸逐張開啟，並與最後正文的 figure、alt、圖說逐一對照。圖中內容、原始 notebook/PDF 與圖說因果均相符。

- 105 秒：語者分類任務，一句音訊對一個 speaker。
- 120 秒：資料筆數 69,438 / 6,000 / 600 類。
- 150 秒：波形、頻譜、mel filter bank、log 特徵。
- 240 秒：metadata 與 mel_len、feature_path。
- 300 秒：等長子序列切窗示意，投影片示例 segment=2。
- 420 秒：d_model=80、nhead=2、被註解的兩層 encoder 與分類頭。
- 540 秒：提交 Id,Category 與檔名／speaker ID。
- 660 秒：Self-attention pooling 對各 frame 學權重。
- 720 秒：Conformer 兩個半步 FFN、attention、convolution 及卷積模組順序。
- 780 秒：AM-softmax 的類別邊界與 margin。
- 1050 秒：Dataset 在過長序列隨機取 segment_len。
- 1080 秒：pad_sequence padding_value=-20，批次形狀。
- 1110 秒：train/valid loader 皆有 drop_last=True。
- 1140 秒：單層 TransformerEncoderLayer 與投影、分類頭定義。
- 1200 秒：forward 的 batch/time 轉置與 mean(dim=1)。
- 1230 秒：warmup 說明及 cosine scheduler 入口。
- 1320 秒：validation 的 eval、no_grad 與批次統計。
- 1380 秒：batch32、warmup1000、total70000 設定。
- 1410 秒：CrossEntropyLoss、AdamW、scheduler、訓練 iterator。
- 1470 秒：InferenceDataset 讀取整段特徵，collate 直接 stack。
- 1508 秒：inference 的資料、checkpoint、output.csv 設定與 main 入口。

路徑：assets/frames/EPerg2UnGaI/frame-SSSSSS.webp。


## 講義全文與修訂結案

已完整讀取以下 19 節：one-utterance-one-speaker、mel-and-real-data、files-and-label-map、random-crop、split-and-loader、shape-through-model、padding-two-places、validation-that-stays-still、training-clock、loss-and-best-checkpoint、change-one-knob、time-order、attention-pooling、conformer、am-softmax、full-utterance-inference、csv-and-checkpoint-path、run-the-small-version、experiment-and-original-submission。12 題的題目、所有選項和解析逐題讀完，數字與正文一致。

本次回饋已全部落實：mel 圖說改成流程最後的 mel-spectrogram；QKᵀ 與 AV 各自 80T² MAC、合計 160T²；AM 圖說明寫 cosine 減 m 再乘 s；AM head 替換整個 pred_layer，forward 與訓練迴圈都傳 targets，推論/evaluate 使用 None；取得 ZIP 的技術步驟移至來源紀錄；12 題選項位置重排。最後 ready 版的 AM 訓練入口已重新讀取，標籤可以沿呼叫鏈送至 margin head。

12 題重排檢查以初版保存的題目物件與 f369a370133458d1ae218db885286105979f81a4be6619c9ca0294278212895d 版本逐題比較：正解文字、題目文字、解析與選項文字集合全部不變。最後 ready 版答案位置維持相同。

| 題號 | 最後答案索引 | 正解／題目／解析／選項集合 |
|---|---:|---|
| 1 | 1 | 四項均不變 |
| 2 | 0 | 四項均不變 |
| 3 | 2 | 四項均不變 |
| 4 | 1 | 四項均不變 |
| 5 | 0 | 四項均不變 |
| 6 | 2 | 四項均不變 |
| 7 | 1 | 四項均不變 |
| 8 | 0 | 四項均不變 |
| 9 | 2 | 四項均不變 |
| 10 | 1 | 四項均不變 |
| 11 | 0 | 四項均不變 |
| 12 | 2 | 四項均不變 |

額外從本機 testdata.json 獨立重算：6,000 句、最短 158、中位數 583、最長 7,676 frames。完整兩頭 float32 score 張量為 2×7,676²×4 bytes，即 449.531372 MiB，支持正文「約 450 MiB」的條件式估算。資料取得紀錄的 11,347,531 bytes 約 11.35 MB；正文已將下載方式移出學習主線。

## 第一手方法文獻

- Self-Attentive Speaker Embeddings for Text-Independent Speaker Verification：https://www.isca-archive.org/interspeech_2018/zhu18_interspeech.pdf
  實際閱讀：第2頁 §2.2，Eq(1)–(3)；ReLU、column-wise softmax、E=HA、單頭mean與多頭。
- Conformer: Convolution-augmented Transformer for Speech Recognition：https://arxiv.org/html/2005.08100v1
  實際閱讀：§2.1–2.4（尤其 Eq(1)）及 Fig1/2文字說明；相對位置、半步FFN與模組順序。
- Additive Margin Softmax for Face Verification：https://arxiv.org/html/1801.05599v4
  實際閱讀：§3.1 Eq(4)–(6) 與 §3.2.1–3.2.2；正規化、cosine margin及scale。

依上述方法段核對，單頭 ReLU attention pooling、Conformer 的兩個半步 FFN／相對位置編碼／最後 LayerNorm，以及 AM-softmax 的正規化與 target margin 均相符。原片全段 ASR 的閱讀由作者 official_catalog 完成，記錄於作者 production；這份 peer 已明列自己的實際閱讀與逐圖範圍。

未結事項：無。
