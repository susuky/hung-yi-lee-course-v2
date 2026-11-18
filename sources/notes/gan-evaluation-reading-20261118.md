# GAN Evaluation 2018 — 完整讀源與算例記錄
更新：2026-11-18（Asia/Taipei）

## 原片
- 影片：IB_ADssBomk
- 下載：sources/video/IB_ADssBomk.mp4
- ffprobe：1808.370068 秒，640×480；音訊到 1808.370068 秒。
- 使用既有 scripts/transcribe_openai_clip.py，OpenAI Audio API，model=gpt-transcribe。
- 四個原始回應全文已逐段閱讀：
  - sources/transcripts/IB_ADssBomk.openai-000000-000480.json
  - sources/transcripts/IB_ADssBomk.openai-000478-000960.json
  - sources/transcripts/IB_ADssBomk.openai-000958-001440.json
  - sources/transcripts/IB_ADssBomk.openai-001438-001808.json
- 請求區間為 0–480、478–960、958–1440、1438–1808.370068，接點交疊兩秒。
- 回應只具有片段界線，沒有逐詞時間；正文的時間連結均取實際影格秒數。
- API 原始回應保留；正文依投影片與原論文校正 ASR 誤聽的 GAN、DCGAN、ACGAN、BiGAN、CycleGAN、EBGAN、LSGAN、MMGAN、NSGAN、Triple GAN 等名稱。

## 圖像
50 張候選原幀全部透過四張聯絡表閱讀；下列正文採用原幀另逐張以原尺寸檢視：
135, 270, 405, 495, 630, 720, 810, 990, 1035, 1285, 1305, 1360, 1600, 1807。
路徑：assets/frames/gan-evaluation-2018/IB_ADssBomk-SSSS.jpg。
最後一張 1807 秒保留影片收尾完整 A–Z 表。

官方 PDF 九頁全文與九頁圖像已讀；4/6/7/8/9 頁另以完整頁面覆核。
- sources/pdf/ml2020-ganevaluation.pdf
- sources/pdf/ml2020-ganevaluation.pptx
- sources/text/ml2020-ganevaluation.json
PPTX 五則備註已讀。
正文採官方 PDF 第9頁與第7頁比較圖裁切；另有三張由實際算例產生的圖，均已檢視。

## 內容涵蓋
- 開場：作業一、二、三的生成結果如何評估，人工挑圖與客觀測量的動機。
- 未見真實資料的平均 log likelihood，普通取樣式 GAN 查密度的問題。
- KDE/Parzen、Gaussian 中心、樣本量與寬度，同學提問的 Gaussian 數量。
- 清楚但覆蓋狹窄的圖片；1% 好模型 + 99% 雜訊的 log penalty。
- 預訓練分類器、單張集中、整批類別邊際、IS 的 entropy 分解。
- Memorization、pixel L1/L2 的平移反例、生成與訓練近鄰。
- DCGAN 說明、生日碰撞實驗、400→0.16M、ALI1000→1M、視覺近重複判準。
- Unrolled GAN 原片圖、mini-batch discrimination、OT-GAN 圖。
- A–Z 全段回顧，包含口述加入的 Conditional GAN、DRAGAN、BEGAN、兩種 LSGAN。
- MMGAN/NSGAN 的名稱與 gradient 飽和差異。
- Progressive Growing 的4×4至1024×1024與G/D逐漸增層。
- 官方 PDF 額外的 FID 比較頁、missing-mode例圖。

## 精確化與補算
- IS 正式式有樣本平均和最外層 exp；投影片展示的是兩項 entropy 的直覺。
- 0.99 noise 混合保留雜訊項時，log差為上界 ln100；噪音密度可忽略時近似等號。
- 400²=160000 是平方量級。等機率分布、400次、50%碰撞的連乘式解約115260.308；N=160000的精確碰撞率0.392963。
- minibatch discrimination 仍替每張圖輸出真假，跨樣本統計提供side information。
- 官方PDF「FIT」校正為FID；一維FID使用標準差差平方。
- 官方PDF表格的loss家族以一致的minimize記號解釋MM/NS，未將來源表格的符號當成可直接執行程式。

## 補充原論文已讀範圍
- 1511.01844：第3–7頁全文。
- 1606.03498：第2–4頁全文。
- 1706.08500：第6頁全文。
- 1711.10337：第2–5頁全文；圖使用官方PDF中的2017版。
- 1706.08224：第1–6頁全文；2017實驗前稿，用以核對原片所引2018版本的相同碰撞實驗。
- 1803.05573：第1–3頁全文。
- 1611.02163、1710.10196、1611.04076、1701.06264：原論文題名與摘要，用於回顧部分的方法辨識。

## 可執行算例
content/examples/gan_evaluation_2018.py 已實際執行，輸出存於 .qa/gan-evaluation-2018/calculations.json。
- IS：3、1、1、1.583409492927473；重複三類原型仍為3。
- ln100=4.605170185988092；RGB32每維bits差0.0021627136034422932。
- 1%模式抽100/299/500次皆沒出現：0.366032、0.0495363、0.00657048。
- minibatch：[0,0,0]→[3,3,3]；[-2,0,2]→[1.15365,1.27067,1.15365]。
- 一維FID：1、5、0。
- D=.001時，MM/NS對logit梯度：-.001、-.999。

## 正文
content/lessons/gan-evaluation-2018.json
22節、16題、19張內容圖：14原幀、2官方投影片圖、3計算圖。

## 內容互審（stt_workflow）
已完整讀22節與16題、算例程式；對照已存論文的IS/minibatch（1606.03498第2–4頁）、OT（1803.05573第2–4頁）、birthday（1706.08224第1–3頁）與FID（1706.08500第6頁），並原生檢視1035/1285/1360秒原幀。公式、題目答案及執行結果一致。noise-mixture標題改為「至多下降4.605」，OT手算明確標為未做熵平滑的L1最優配對，實際W則標明熵平滑與Sinkhorn。MM/NS對logit另做中央差分，結果約−0.001、−0.999；生日整數支持集115260/115261的碰撞率跨過0.5。未改算例程式與共享紀錄。
