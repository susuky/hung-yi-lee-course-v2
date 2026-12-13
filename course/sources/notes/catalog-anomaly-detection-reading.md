# ML2021 HW8：Anomaly Detection 完整來源閱讀

日期：2026-11-10  
作者：official_catalog  
講義：anomaly-detection-workshop  
課表 item：ml2021-spring-t01-r011

## 官方來源與本地檔案

- 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 中文助教影片：https://www.youtube.com/watch?v=xkpXP4byXqk
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW08/HW08.pdf
- 官方 Colab：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW08/HW08.ipynb
- 原始 notebook：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW08/HW08.ipynb
- 英文影片 pKMJK2gldiI 僅取得 metadata，未下載、未閱讀，保留待讀狀態。

主要取得紀錄：sources/notes/catalog-anomaly-detection-acquisition.json。中文媒體 1280×720，長度 1543.430385 秒；sources/video/xkpXP4byXqk.mp4、sources/audio/xkpXP4byXqk.wav。PDF 28 頁，sources/pdf/ml2021-hw08.pdf；逐頁文字 sources/text/ml2021-hw08.json，逐頁影像 assets/slides/ml2021-hw08/page-001.webp 至 page-028.webp。

Notebook 36 cells（0–35）全部 code／markdown／文字輸出已讀；展開文字 sources/code/ml2021-hw08-source.txt 共 624 行，原檔 sources/code/ml2021-hw08.ipynb。cell35 內嵌 PNG 已另外保存並原尺寸查看：assets/slides/ml2021-hw08/notebook-training-curve.png。原檔保持來源內容。

## 影片完整閱讀

無公開作者字幕或自動字幕。faster-whisper small，CPU int8、threads=2、beam=5、VAD、非 batch、initial_prompt=None、condition_on_previous_text=False。

- 全片 ASR：sources/transcripts/xkpXP4byXqk.asr.json。
- 470 段全文讀完：0–159、160–319、320–469 三段順序閱讀。
- 第一段 1.97 秒，最後一段到 1541.46 秒；媒體長度 1543.430385 秒。
- 尾段是提問與結束語；來源處理範圍至媒體結尾。
- Autoencoder、normal/anomaly、ROC、MSE 等英文詞在 ASR 中多有誤認；講義用實際原幀、PDF 與 notebook 互相核對。沒有把 ASR 字面錯字寫入教學。

內容閱讀順序：

| 範圍（秒） | 讀到的內容 |
|---|---|
| 0–125 | 只用正常圖訓練；正常／異常示意；約十四萬張 64×64 正常人臉與混合測試 |
| 126–251 | Autoencoder 重建、訓練 MSE、重建誤差作異常分數；助教提及可保留正常資料驗證 |
| 255–523 | threshold、accuracy 動機、分數分布、ROC 定義；約 461–478 秒短暫連線停頓 |
| 525–688 | threshold 掃描、FPR／TPR、曲線往左上方的意義 |
| 689–876 | Id,Predicted CSV 與五筆分數 ROC 算例 |
| 877–960 | 當年評分、FCN／較小 CNN／較小 batch／BatchNorm／較長訓練 |
| 961–1067 | 額外 CNN classifier，正常重建 D(E(x)) 與隨機 latent 生成 D(z) 的兩種標記；OCGAN 方法入口 |
| 1068–1183 | baseline 參數與時間、訓練曲線、交件規則 |
| 1184–1337 | Colab、下載點、1.64 GB 壓縮包、解壓、imports |
| 1338–1420 | 實際 shape、seed、FCN／CNN／VAE／Resnet、Dataset 正規化 |
| 1421–1488 | 模型選擇、Adam、train loop、best 與 last |
| 1489–1543.430 | 推論分數、CSV 預覽與片尾 |

## PDF 與 notebook 全文核對重點

28 頁 PDF 已逐頁全文閱讀。p14 CSV 與 p17 ROC 表另外看原頁；其他圖與原片採用幀對照。cell35 的原始訓練曲線也已看圖。

- p6 寫約 140k／20k；notebook cell14 保存精確 shape：train=(140001,64,64,3)，test=(19999,64,64,3)。dtype 沒有保存，因此正文請讀者印自己檔案的 dtype／range。
- cell22 FCN 壓到 3 維；原 CNN 四層壓到 96×4×4，medium 提示移除最後 encoder 48→96 與第一 decoder 96→48，改成 48×8×8。
- cell22 VAE 的 μ／logvar 分支都接 ReLU；loss_vae 的 MSE criterion 為 mean，KL 為全批 sum；forward 在 eval 仍每次採樣；noise 裝置依 cuda.is_available 決定。
- cell22 Resnet 的末端 Sigmoid 與 [-1,1] 目標值域不同；部分 BN 以 batch_size>1 決定執行，正文提供具體調整方向。
- cell24 先換 CHW，再 float32，以 2*x/255−1 正規化。影片口述與 ASR 的範圍以這段明確原碼及原幀為準。
- cell27 batch=10000，原字典同時實例化四種模型；cell29 np.mean(batch losses) 選 best，最後另存 last。
- cell32 取得的 notebook 寫死 last_model_cnn.pt；影片推論畫面示範過 CHECKPOINT.pt 與 best_model.pt。正文依兩個來源的實際內容分別敘述。
- cell33 逐元素 MSE 後按每張圖 sum，再 sqrt，所以輸出的 score 為 L2；Id 由 0 起，保持原測試順序。
- 已保存輸出有 shape、下載紀錄、首輪 progress 與 baseline 原圖；本次重跑的 20 輪數字另列 experiments/output/anomaly-detection-workshop/checks.json。

### ROC 原表的欄位差異

PDF p15 與原片 723 秒：scores=[11383,256676,862365,152435,848171]，labels=[0,1,1,0,0]；由高到低的 ID 為 [2,4,1,3,0]。

PDF p16／原片 786 秒的 FP／TP 累計與這個順序一致。

PDF p17／原片 849、872 秒：左表的 ID／score／label 改成低分到高分 [0,3,1,4,2]，FP／TP rate 欄卻保留原本由高到低的順序；右側 ROC 曲線與 AUC=5/6 是正確的。

講義採 p15–16 原幀，完整重算對齊的表格並另繪 ROC。p17 原幀保存在來源候選資料，沒有採入正文，避免把錯位欄位帶進閱讀流程。原始 PDF／影片內容保持原樣。

### 資料取得範圍

sources/notes/catalog-anomaly-detection-data-acquisition.json 保存兩個官方 notebook 下載點的 HTTP 回應。只請求 bytes=0-131071，主要網址 15XWO-zI-AKW0igfwSydmwSGa8ENb9wCg 與第一備援 167SejKP7vLB2sbHfQHJii8-WisYoTmLH 均回 404。

沒有下載官方 1.64 GB 陣列包。正文的 140001／19999 是原 notebook 保存輸出；CPU 訓練使用本篇程式生成的 64×64 RGB 橫線／直線。原資料的訓練成績未列成本次結果。

## 原幀與圖說

共 40 張候選，全部原尺寸逐張看過：

58, 88, 139, 202, 239, 321, 383, 449, 554, 591, 639, 690, 723, 786, 849, 872, 920, 983, 1074, 1088, 1117, 1166, 1234, 1344, 1351, 1372, 1376, 1379, 1382, 1385, 1388, 1404, 1437, 1445, 1456, 1481, 1496, 1508, 1521, 1538。

正文採用 28 張：

58, 88, 139, 202, 321, 383, 449, 554, 639, 690, 723, 786, 920, 1074, 1117, 1166, 1234, 1344, 1351, 1372, 1376, 1379, 1385, 1404, 1437, 1481, 1496, 1521。

其餘依原因排除：239／591／983／1088／1382／1508 為相近重複畫面；849／872 為上述錯位表；1388 與 1385 內容重疊，保留更完整的 forward／loss；1445／1456 以 1481 更完整清楚的 loop 代替；1538 為片尾回到 notebook 標題。

每張採用幀有 alt、點開原圖與精確秒數回看片段。sources/frames/xkpXP4byXqk.json 保存全部候選。另有兩張實跑圖（ROC、三聯重建）與一張 notebook 原圖，均原尺寸檢視，合計 31 張圖。

## 實跑內容與界線

程式：experiments/anomaly_detection_workshop.py，486 行。  
命令：.qa\torch-env\Scripts\python.exe experiments\anomaly_detection_workshop.py。  
原 process 97d43b5016684d55a41f2c063eee02a0 已 exit 0，輸出完全讀取。  
結果：experiments/output/anomaly-detection-workshop/checks.json，1134 行全部讀完。  
環境：Python 3.12.14、torch 2.15.0+cpu、numpy 2.5.4、matplotlib 3.11.2，CPU 2 threads。

- AST 直接載入原 cell22 的 FCN／CNN／VAE／loss_vae，逐層 shape／參數實算：3176419／194955／65835；自建 medium CNN=47355、BN 版=47595。
- 正規化、固定大小三種誤差單位、不同大小改變 SSE／MSE 排序。
- 五筆來源分數以 ROC 面積與正負配對各算一次，皆 5/6；縮放／開根號同值、反向 1/6、切成二元分數 7/12、全平手 1/2；逐 batch min–max 的反例由 1 降到 .5。
- 正常資料無正類時，AUC 函式拒絕輸入。
- VAE 原 loss 同樣本 B2=7.5／重複 B4=10；逐例平均版均 6.25。原 eval 兩次重建差 .20083457、decode(mu) 差 0，std 下界為 1。
- Resnet 僅核原碼與末端 Sigmoid 值域算例，未執行 torchvision Resnet 訓練。
- 14 個滿 batch 加 1 張尾批的 loss：等 batch 平均 .076；按圖加權 .0100070714。
- BN 隨機初始模型的同圖／不同同批夥伴：train 最大差1.24220896、eval 0。
- 自建資料64張正常train、16張正常valid、32張獨立mixedtest；20 epochs、160 updates、Adam .001、batch8；按normal valid MSE選checkpoint。初始 .38003249、最佳 .0178826265、第20輪，toy AUC=1。
- 16張正常valid選95% higher quantile=17.0168495，嚴格大於的valid誤報0/16；toy test FPR0、TPR1。正文解釋16樣本的6.25%刻度。
- checkpoint重載差0；test batch1／7分數最大差3.8147e−6。
- CSV倒序rows恢復0–31；重複／缺漏ID被拒絕。

小訓練沒有把 mixed test 標記用在 checkpoint 選擇；兩類 test 標記僅在最後計算 AUC／TPR／FPR。可下載的圖例依原 ID 取每類前四張，沒有用分數挑最漂亮的樣本。

## 補充一手文件

詳見 sources/notes/catalog-anomaly-detection-reference-acquisition.json。PyTorch MSELoss 與 scikit-learn ROC API 閱讀相關完整定義；OCGAN 沿官方 PDF p20 連結讀摘要，正文只寫摘要支持的方法入口。

## 成稿與渲染

正式稿：content/lessons/anomaly-detection-workshop.json，status=ready。23節、12題；正解位置0／1／2／3各3題。原幀28張，總圖31張。正式稿的 KaTeX94式、HTML111個href/src、圖片alt／放大／時間碼與本地來源路徑檢查通過，紀錄 .qa/anomaly-detection-reference-math-audit.json。

## 交叉審閱結果

- root：23節與12題全文讀完；原幀723／786／1385秒、五筆ROC實算圖、toy8欄三聯圖、notebook保存曲線實際看圖。FPR段已修成正常驗證可估FPR，加入異常標記後算TPR／完整ROC／AUC；平均loss標題採直接提問。全文通過。
- learning_methods：helper與1134行checks全文、原notebook cells22／24／27／29／32／33、指定12節正文完整核對；五模型參數、VAE reduction、ROC／AUC、正常驗證選模、mixed test最後評估、BN模式恢復與CSV ID排序全部通過。另用Fraction獨立算術及32列實際CSV逐ID比對，無待修項。
- learning覆核紀錄：sources/notes/learning-methods-cross-hw8-20261110.md；獨立數值：sources/notes/learning-methods-cross-hw8-numerics-20261110.json。作者已全文讀取74行覆核紀錄。
- 正式交付前以相同檢查重新驗正式稿，94式與所有引用通過；沒有因peer覆核再跑訓練。
