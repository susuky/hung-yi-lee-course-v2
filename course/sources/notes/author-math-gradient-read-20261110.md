# Gradient / Adaptive optimizers — 來源全文閱讀紀錄

日期：2026-11-10。作者：math_lessons。
講義：gradient-optimization、adaptive-optimizers。
官方課程脈絡：2021 Spring，Optimization／類神經網路訓練不起來怎麼辦三部曲，課表 https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php 。沿 sources/catalog.json 中實際影片 ID 與 occurrence 查找；其他年份重用同片的 occurrence 保留，未製作的語言版本各自維持原進度。

## 逐字稿實際閱讀

| 影片 ID | 作者繁中字幕 | 完整閱讀批次（含端點） | 第一／最後字幕（秒） | 原片實測長度（秒） |
|---|---:|---|---|---:|
| QW6uINn7uGk | 855 段 | 1–290、291–550、551–855 | 14.50／2023.48 | 2024.617506 |
| zzbr1h9sF54 | 800 段 | 1–280、281–550、551–800 | 1.26／1846.83 | 1858.409070 |
| HYUXEeh3kwY | 980 段 | 1–250、251–500、501–750、751–980 | 2.09／2261.67 | 2261.971882 |

共 2,635 段，全部實際讀過，未以搜尋片段替代全文。JSON、VTT 與逐行可讀版均在 sources/transcripts/<ID>.zh-TW.* 及 <ID>.zh-TW-readable.txt。原片在 sources/video/<ID>.mp4。

### 字幕邊界核讀

先以 ffprobe／音量檢查定位，再對有聲的短區間轉錄，三份 recheck JSON 全文讀完：

- sources/transcripts/rechecks/QW6uINn7uGk-boundary-000000-000028.json：涵蓋作者字幕之前的 0–14.5 秒及重疊區。內容是開始上課、銜接 optimization 失敗與先前攻略，沒有未納入的核心推導。
- sources/transcripts/rechecks/QW6uINn7uGk-boundary-002017-002024.json：尾段「停一下看看大家有沒有問題」的最後字音；無新增教學概念。
- sources/transcripts/rechecks/zzbr1h9sF54-boundary-001838-001858.json：字幕結束後為講到 6:20、下課與致謝，已核讀。
- zzbr1h9sF54 0–1.26 秒最高音量約 −60.2 dB。
- HYUXEeh3kwY 0–2.09 秒約 −44.4 dB；2261.67–2261.971882 秒約 −46.4 dB。皆為短空白邊界，無新增口述。

短 ASR 使用 small / int8 / CPU threads=2、unbatched、無 initial_prompt。scripts/author_math_gradient_boundary_asr.py 成功 process 33d94b8f69a44af5863ff1b07e50b23a，exit 0，輸出已完整 drain。初次 PyAV metadata_errors 相容性錯誤的執行未列為成功；改以 wave 讀 PCM 後完成。

## PDF 閱讀

- sources/pdf/ml2021-small-gradient-v7.pdf、sources/text/ml2021-small-gradient-v7.json：第 1–37 頁文字全文。原始來源 https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/small-gradient-v7.pdf 。
- sources/pdf/ml2021-optimizer-v4.pdf、sources/text/ml2021-optimizer-v4.json：第 1–19 頁文字全文。原始來源 https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/optimizer_v4.pdf 。
- 共 56 頁。另獨立逐圖查看 small-gradient 第 15 頁（minimum ratio）、optimizer 第 6 頁（歷史 RMS 平均）、第 9 頁（RMSprop 初值）；其他教學圖表由下列原片關鍵幀與完整字幕連同前後文核對。

## 原片內容與講義對應

### QW6uINn7uGk

14–260 秒：loss 停滯、平台、local minimum、saddle。
296–809 秒：Taylor 展開、梯度與 Hessian、特徵方向、正定／負定／不定。
821–1172 秒：兩個線性權重與 L=(1−ab)²；一二階導數。
1174–1532 秒：負特徵向量與下降方向、完整 Hessian 的成本。
1557–1844 秒：高維空間與低維切面，loss landscape。
1846–2023 秒：minimum ratio 實驗與下一段銜接。

正文保留完整梯度與 Hessian 推導，另加非零位移條件、含零特徵值的高階例子。沿 (1,1) 的步長以 epsilon 明列：epsilon=.1 的 loss=.9801，epsilon=2 的 loss=9；下降區間 0<|epsilon|<sqrt(2)。在 ab=1 處以特徵值 4/0 說明零方向；minimum ratio 原圖只按該圖可確認的定義敘述，未推定它就是 HW2 的 Gauss–Newton block。

### zzbr1h9sF54

0–320 秒：batch、epoch、shuffle、20 筆資料的更新次數。
350–650 秒：MNIST / V100 的每 update、每 epoch 時間與 60,000 筆資料。
727–1031 秒：MNIST/CIFAR 訓練與驗證圖、不同 batch loss、Keskar 論文表。
1042–1356 秒：flat/sharp、測試地形移動示意、大 batch 研究。
1358–1839 秒：momentum 球圖、向量合成、遞迴與展開、梯度零或反向時的運動。
1847 秒後：下課致謝，另有邊界核讀。

原圖 C2 train 皆 99.99%，SB test=89.24%、LB test=87.26%，差 1.98 pp；1016–1025 秒口述對小／大 batch 的指稱有對調，正文按原表數字。GPU 耗時與 batch 對比標明原片的模型／硬體設定，未改寫為現今通用 benchmark。另以相同函數 y=abx 在 (1,1)/(10,.1) 的 Hessian 4/200.02，具體交代 flatness 的座標尺度。

### HYUXEeh3kwY

0–305 秒：loss 平而梯度仍大的觀察；前片 critical-point 圖的取得方式。
314–559 秒：狹谷的大步振盪與小步慢速。
562–1030 秒：per-parameter scaling、歷史 RMS 平均。
1030–1394 秒：位置變動、RMSprop 的近期記憶與初始化。
1395–1471 秒：Adam Algorithm 1。
1472–1729 秒：歷史 RMS 在終點附近擺動、learning-rate decay。
1730–2049 秒：warmup、ResNet 與 Transformer 排程、初期估計波動的說明。
2049–2179 秒：方向歷史、平方尺度與全域排程的組合。
2184–2199 秒：兩支助教中文延伸影片（僅保留延伸連結）。
2202–2261 秒：模型設計、activation、normalization 與地形。

正文將原片從 0 起算的更新步數統一為 t=1,2,...；歷史加總改用 k，修正原投影片重複使用 i/t 的索引。明列歷史 RMS mean 與標準 AdaGrad sum 的 sqrt(t) 因子，以及 1/sqrt(t) learning-rate schedule 的精確抵消。RMSprop 對照課堂 v1=g1² 與 PyTorch v0=0；Adam 補完整 bias correction 與四步算例。這些補充都有 primary documentation 與實跑對照。

## 原片畫面檢視

三片皆原生 960×720，scripts/extract_keyframes.py 沿用專案輸出 1280×960 WebP；屬放大輸出，未新增原片細節。共 52 張候選幀均逐張以原尺寸開啟查看，contact sheet 只用於索引。

- QW6uINn7uGk：0, 10, 160, 325, 480, 540, 800, 900, 1025, 1150, 1344, 1450, 1770, 1947, 2013 秒。
- zzbr1h9sF54：90, 128, 235, 425, 620, 798, 904, 1010, 1135, 1248, 1338, 1410, 1476, 1615, 1735, 1834, 1853 秒。
- HYUXEeh3kwY：120, 270, 415, 510, 720, 940, 1015, 1088, 1275, 1384, 1440, 1613, 1716, 1778, 1890, 1940, 2030, 2155, 2192, 2255 秒。

採用畫面由最終講義逐 section 的 img src 擷取到 production，封面／邊界圖不當成教學採用圖。兩篇預計共 38 張採用原幀，3 張另外標明為本篇精算的 SVG。

三張精算圖（saddle-directions、ravine-trajectories、adaptive-memory-and-schedule）均已實際開啟 PNG 預覽。ravine 圖最初發散軌跡壓縮了左側近景，改為左側僅保留 eta=.005/.01、右側 loss 保留三種 eta，最終 PNG 已再看過。這是 plot-only 修改；原始數值結果與其 script_sha256 保留。

## 補充第一手來源的實讀範圍

- https://arxiv.org/pdf/1412.6980 ：實讀瀏覽回傳第 1–5 頁相關段落（lines 0–414），含 Algorithm 1、Section 2 更新、Section 3 零初始偏差修正、Section 5 與 RMSprop/AdaGrad 的對照。沒有將全文後續收斂證明列為已讀。
- https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adagrad.html ：實讀演算法式與 initial_accumulator_value、lr_decay、epsilon 定義。
- https://docs.pytorch.org/docs/main/generated/torch.optim.RMSprop.html ：實讀 zero initialization、uncentered 累積、momentum buffer、epsilon 在 sqrt 外的定義；本篇實跑 PyTorch 2.15。
- https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html ：實讀 raw-gradient momentum buffer 與 learning-rate 放置位置的差異。
- https://jmlr.org/papers/v12/duchi11a.html ：只讀 abstract／書目頁；正文精確算法主要按上列 official algorithm 與 Adam 第 5 節對照。

## 數值與交叉校閱

experiments/math_gradient_examples.py 原實跑 SHA 9f938e6041e5ec9660ee1ebaa4b468418938bc9049da373c40e54e053c86b23b，553 行；float64 / CPU threads=2，19 組、206 checks，全部通過，最大絕對核對誤差約 1.87359e−11。process 7e8896cbe16e4a0798e9ce869a6744d5 exit 0，已 drain。

結果：experiments/output/math-gradient/results.json，SHA 0c0b1601bce4a3030c22bd8b5cfdf3ac2192a059c11bf85426743380538c2dee，共 4021 行。圖面修訂後 source SHA 4fe1e8dc50aa200815fc899e267acb2c8da0ffefe3148de110a3e23b2eaf052c；純重畫記錄在 sources/notes/author-math-gradient-plot-revision-20261110.json。

root 已完整讀 553 行原實驗碼及兩篇 45 節／29 題，數學與手算通過；提出的 PDF read scope、noise-floor 曲線敘述、ravine 圖說修訂均已納入。最終公式／snippet 與原圖交叉範圍另由 peer、render-check 與 production 檔記錄，依實際結果填入。
