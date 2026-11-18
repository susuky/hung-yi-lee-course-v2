# Normalizing Flow 完整閱讀與製作紀錄

日期：2026-11-10
作者：learning_methods
講義：normalizing-flow
原片：uXY18nzdSsM，Flow-based Generative Model，約 67:51
官方沿用課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php
來源年度：2019；2024 官方課表明示「Flow-based Method (2019 機器學習)」，2019 官方播放清單第 59 支，2020–2025 多年沿用同一影片。

## 完整來源閱讀

- 影片檔 sources/video/uXY18nzdSsM.mp4，原始 640×480，4070.948805 秒，11,316,003 bytes。
- 音訊 sources/audio/uXY18nzdSsM.m4a。
- 公開 creator 與 automatic subtitles 清單均為空；使用本機 ASR。
- ASR sources/transcripts/uXY18nzdSsM.asr.json：faster-whisper small、CPU int8、threads=2、unbatched、無 initial prompt、condition_on_previous_text=false、VAD。
- 原 ASR process 9ab6c0c3455d4b14910cf13f9d219b37，exit 0，已讀到 cursor 4193；1110.5 秒完成，1,674 cues，audio duration 4071.1546875。
- 1,674 段皆依序讀完，第一段 0.11 秒，最後一段 4068.02 秒；影片尾端剩餘畫面對照最後原幀與 PDF。下表為實際已讀 cue 範圍（0-based，含兩端）：
  - 0–119，0.11–266.05 秒
  - 120–299，266.05–767.38 秒
  - 300–479，767.38–1211.26 秒
  - 480–659，1211.26–1646.2 秒
  - 660–839，1646.2–2095.83 秒
  - 840–999，2095.83–2554.06 秒
  - 1000–1119，2554.06–2850.08 秒
  - 1120–1199，2850.08–3036.26 秒
  - 1200–1319，3036.26–3317.5 秒
  - 1320–1479，3317.5–3672.2 秒
  - 1480–1673，3672.56–4068.02 秒
- 完整官方 PDF sources/pdf/ml2020-flow-v7.pdf，30 頁，SHA256 22988ed027bd68af9e2186f39a0f70a4744b4ba5e264ce3d8e9633b2cb9925c2。
- 全文抽取 sources/text/ml2020-flow-v7.json 的 30 頁均已讀；.qa/normalizing-flow-pdf/page-001.png 至 page-030.png 均以原尺寸逐頁檢視。
- 25 張採用原片關鍵幀均以原尺寸逐張檢視；逐圖觀察見 normalizing-flow-frame-review-20261110.json。三次擷取 process fe2a552b11114bd08abc08007ee11b25、97a779c8258b4633842d08bf9adb89e0、d9cf24ecfd9d4d1c94d4b6b15a07ac96 皆 exit 0；最後 frame manifest 含 25 張。

## 術語與公式核對

ASR 的 Flow／Glow／GAN／Jacobian／coupling／Real NVP／WaveGlow 有多處音譯或同音錯字，講義皆依原 PDF、原幀及原論文寫正確名稱。原轉錄文字保留，reviewed 代表全文已讀並交叉核對。
- G 固定表示生成 z→x，f=G⁻¹ 表示編碼 x→z；課堂部分頁面把一般生成函數寫作 f，圖說明確對照。
- J_f(x)=J_G(z)⁻¹ 的比較位置滿足 x=G(z)；非線性各層使用各自當下輸入。
- PDF 13–17 的密度變換含絕對值；純文字抽取遺漏部分豎線，已以原頁核實，未聲稱原圖缺少絕對值。
- 多層 logdet 正文以 k 索引各層，逐層在 h_(k−1)、h_k 評估。原片最下求和式字樣以正文的明確層索引補足。
- 3742 秒原幀（PDF p25）Jacobian 左下格的分母印成 z2，應是 z1；講義圖說明寫 ∂x_i/∂z_j=w_ij，J=W 的結論正確。
- 原片全域把所有 z 壓成零的討論，講義使用一維編碼 z=ax、a→0 的實際 NLL 分析，保留「整個映射收縮」的條件。
- 原片 2019 年的相對影像品質、歷史語音速度與演示玩笑未寫成當前一般結論；應用段落直接說明實際映射與訓練目標。

## 第一手補充閱讀範圍

- NICE https://arxiv.org/html/1410.8516v6 ：§2、§3.1–3.4，及 §5.1 的 dequantization 設定。
- Real NVP https://arxiv.org/html/1605.08803v3 ：§3.2–3.7、§4.1，含 affine coupling、checkerboard/channel mask、squeeze、多尺度分解及概似。
- Glow https://arxiv.org/html/1807.03039v2 ：§2、§3.1–3.3、Table 1，及 §6 插值與屬性方向。
- WaveGlow https://arxiv.org/abs/1811.00002 ：摘要，mel-spectrogram 條件與最大概似。
- Parallel WaveNet https://arxiv.org/abs/1711.10433 ：摘要，probability density distillation 的教師／學生順序。
- 以上範圍已在講義 sources.read 分別標出；未將補充論文標成全文已讀。

## 可重跑數值與圖

experiments/normalizing_flow_workshop.py：實跑版 376 行 SHA256 6bbad7a8f1d429b909c474d71c3f53cce9f4a6e85c2ddaaceb3cb783b656f3d4。
現行 377 行 SHA256 9442f5a3e3b047543a8311667a320f2516b4833356890952dd292023291543e1；唯一定稿差異是 area 圖加入共同 x/y 軸範圍 [-2.2,2.2]。數值與訓練程式未改。
實跑 process 510969b519814298ada18cf7e015253d，exit 0，cursor 1268。
results.json 1,144 行已全文讀完，SHA256 539efd4bd39899d62a7a07f9766e6a20d7561573dab3af691acfdf68e019ee60。內含 8 組例子、43 項通過檢查與 11 個訓練點。
2,500-step 真實訓練使用 8,192 train／8,192 held-out、4,744 參數、Adam .001、batch256、seed20261110；held-out NLL 2.61905265→2.13518500，oracle 同批 2.13065982。
area 圖另由 .qa/redraw-normalizing-density.py 只重畫圖，process 690bea59f942411e891dda1dd22ed626，exit 0。三張計算圖作者均原尺寸查看；正確共同軸與 legend 均可讀。

## 交叉覆核與渲染

- math_lessons 完整讀 377 行程式、1,144 行結果、43 checks 並看三圖，PASS。紀錄 sources/notes/math-cross-normalizing-flow-numerics-20261110.md，SHA256 d86195091e249daaa576fee03a040b458313dcd7bae5a4c516b0c1b965833d62。
- root 三張實算圖原尺寸覆核 PASS：同座標面積 4→8、密度 1/4→1/8；scale MLE 的 encoding 方向與 optimum；tiny-flow 四格位置與 NLL、oracle 對齊。
- 初稿 .qa/normalizing-flow-draft.json，SHA256 ee81d590333eac745d0ee01aa74a60d081e0aaa5549f2e953cc1a09bc7a25f75，27 節、25 原幀＋3 圖、12 題。
- 初稿 scoped 驗證 .qa/normalizing-flow-render-check-20261110.json：364 式皆由目前 vendored KaTeX 實際渲染；HTML 數學文字保留、97 引用存在、0 問題、0 draft dependency。
- root 已完整讀完 27 節與 12 題，另原尺寸覆核三張實算圖與 2583／3175／3742 秒原幀，PASS。接收紀錄 sources/notes/normalizing-flow-peer-acceptance-20261110.md。
- 正式 content/lessons/normalizing-flow.json，SHA256 d5cb53a7783e7e701c3306e86ba033af04bcc812dbd921c49388caa6b19f8850；相對已審初稿只改 status=ready。正式路徑 364 式與 97 引用再次驗證通過。
- ASR reviewed=true，全部 1,674 cues 已讀範圍保存在轉錄 metadata；原字幕文字未改。來源 uXY18nzdSsM 本次 complete，無未完成範圍。

## 執行方式

```powershell
.qa/torch-env/Scripts/python.exe experiments/normalizing_flow_workshop.py
.venv/Scripts/python.exe .qa/validate-generation25-render.py content/lessons/normalizing-flow.json
```
