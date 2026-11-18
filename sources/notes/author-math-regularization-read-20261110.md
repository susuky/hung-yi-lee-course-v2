# Activation 與正則化／Dropout：來源全文閱讀及成稿紀錄

日期：2026-11-10；作者：math_lessons。兩篇皆已 ready，root 完成全文、數值及指定圖片交叉覆核。

## 全片與完整投影片

- 影片：ML Lecture 9-1: Tips for Training DNN，xki61j7z-30，2016-11-04 上傳；影片長 5162.097778 秒，原生 960×720。
- 影片檔：sources/video/xki61j7z-30.mp4。
- 公開 zh-TW 字幕：sources/transcripts/xki61j7z-30.zh-TW.json；1807 段全文已讀，範圍 0–5162.8 秒。
- 實際讀取段號：1–300、301–620、621–940、941–1260、1261–1560、1561–1807。最後一段為片尾，超出媒體長度約 0.702 秒。
- 投影片：sources/pdf/ml2020-dnn-tip.pdf，全 52 頁；文字檔 sources/text/ml2020-dnn-tip.json。第 50–52 頁為文件分類附錄，影片在 Dropout 後結束。
- 課程脈絡：2016 Fall 原講課；2017 Fall、2019 Spring、2020 Spring 及 2025 Fall 官方課表沿用此講座。

## 逐段內容落點

| 秒數 | 原片內容 | 講義落點 |
|---|---|---|
| 0–622.26 | training/held-out diagnosis and deeper-network training error | activation-functions; training-diagnosis |
| 622.3–750 | outro/interlude and restart | context |
| 751–1017 | sigmoid saturation and vanishing gradients | activation-functions |
| 1018–1077 | historical layer-wise pretraining context | activation-functions historical context |
| 1078–1440 | ReLU and active affine regions | activation-functions |
| 1442–1504 | Leaky ReLU and PReLU | activation-functions |
| 1507–2147 | Maxout forward values, envelopes, selected branches and training | activation-functions |
| 2148–2490 | AdaGrad and RMSprop | regularization-dropout optimizer bridge; adaptive-optimizers |
| 2493–2610 | critical-point intuition | gradient-optimization |
| 2611–3126 | momentum | regularization-dropout optimizer bridge; gradient-optimization |
| 3128–3286 | Adam and bias correction | regularization-dropout; adaptive-optimizers |
| 3296–3460 | validation-based early stopping | regularization-dropout |
| 3461–3875 | L2, weight decay and early stopping comparison | regularization-dropout |
| 3878–4182 | L1, fixed sign shrinkage and sparse weights | regularization-dropout |
| 4183–4219 | brain analogy | context |
| 4220–4425 | Dropout train/evaluation scaling | regularization-dropout |
| 4426–4497 | Dropout metaphors | context |
| 4499–4604 | expected preactivation and weight scaling | regularization-dropout |
| 4607–4858 | ensembles, subnetworks and parameter sharing | regularization-dropout |
| 4859–4919 | approximate model averaging | regularization-dropout |
| 4924–5067 | four linear masks and exact linear average | regularization-dropout |
| 5072–5156 | nonlinearity and ReLU/Maxout with Dropout | regularization-dropout |
| 5159–5162.8 | outro | context |

## 原片畫面與圖說

共抽取 46 個候選時點，6 張 contact sheets 全部檢視，36 張原片畫面另以完整尺寸逐張查看；採用 34 張：activation 15 張、regularization 19 張。現有抽圖腳本將 960×720 放大至 1280×960，來源解析度及放大資訊已寫入 production。

逐張檢視範圍：400, 714, 785, 969, 1100, 1225, 1245, 1500, 1597, 1655, 1818, 1898, 1948, 1996, 2120, 2185, 2410, 2860, 3243, 3410, 3520, 3585, 3830, 3970, 4015, 4120, 4268, 4295, 4377, 4556, 4585, 4680, 4835, 4915, 5004, 5039。

採用時點：400, 714, 785, 969, 1100, 1225, 1245, 1500, 1597, 1655, 1818, 1898, 1948, 1996, 2120, 2185, 2410, 2860, 3243, 3410, 3520, 3585, 3830, 3970, 4120, 4295, 4377, 4556, 4585, 4680, 4835, 4915, 5004, 5039。

圖說已核對以下原片細節：1948 秒右側三支圖留白；1996 秒符號圖的第一層勝出分支與 1655 秒數字例子分開說明；3970 秒 L1 投影片的 λ/2 與下一行梯度係數差異明列；4120 秒兩種收縮更新並列；4377 秒縮放作用在接收被遮住 activation 的連結；5039 秒使用線性輸出精確平均的條件。

另由既有實跑結果製作 6 張 SVG/PNG。作者及 root 均逐張實看；繪圖腳本只讀結果檔，未重新訓練。

## 第一手文獻與實作

- maxout-goodfellow-2013：{"path": "sources/papers/maxout-goodfellow-2013.pdf", "text": "sources/papers/maxout-goodfellow-2013-text.json", "pages": 9, "read_pages": [[1, 9]], "full_read": true, "note": "Page 5 was reread separately after a long output was truncated."}。
- dropout-srivastava-2014：{"path": "sources/papers/dropout-srivastava-2014.pdf", "text": "sources/papers/dropout-srivastava-2014-text.json", "pages": 30, "read_pages": [[1, 3], [5, 6], [22, 23], [25, 26]], "additional_scope": "Section 9 preface, PDF page 21, via web text.", "full_read": false}。
- adamw-1711.05101v3：{"path": "sources/papers/adamw-1711.05101v3.pdf", "text": "sources/papers/adamw-1711.05101v3-text.json", "pages": 19, "read_pages": [[1, 4], [10, 13]], "full_read": false, "scope": "Section 2, algorithm, Appendix A proof; pages 10–11 references and Appendix B schedule also read."}。
- he-prelu-2015：{"url": "https://arxiv.org/html/1502.01852v1", "read_scope": "HTML lines 27–185, especially Sections 2.1 and 2.2 through Eq. 15.", "full_read": false}。
- pytorch-2.15-dropout：{"urls": ["https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout2d.html", "https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.PReLU.html"], "read_scope": "Relevant class bodies and algorithm/parameter descriptions; Dropout 560–601, Dropout2d 560–587, AdamW 379–433, PReLU 560–605."}。
- installed-torch-reference：{"path": "sources/code/math-regularization-torch-excerpts.json", "read_scope": "Full saved excerpts: Adam._init_group, AdamW.__init__, Dropout.forward, Dropout2d.forward, Adam._single_tensor_adam decay logic.", "version": "2.15.0+cpu"}。

## 實算與正文驗證

- activation-functions：24 節、16 題；16 組數值、83 項核對；302 式 KaTeX 實際渲染；61 個引用；2 段內文程式成功執行。
  程式 experiments/math_activation_examples.py（4dd91bf1ddf62d50215964301cad181c1657905680a084ce7c32a55e0e92b7f7）；結果 experiments/output/activation-functions/results.json（42e8e6cf13001e73d448897941268dd03491afdc0991387a25a4b10b1289a316）。
- regularization-dropout：29 節、18 題；20 組數值、95 項核對；397 式 KaTeX 實際渲染；76 個引用；2 段內文程式成功執行。
  程式 experiments/math_regularization_examples.py（d75cb8c104560521729d65a47b519fa83a4dfe957a7a42ffd13bc5e227bd9599）；結果 experiments/output/regularization-dropout/results.json（941c815c988e56a711cd31c77c50c557b29a8469b7e5ddc717001fd7ae5a5ffc）。

Activation 的 Maxout 隱藏交點由原先誤寫的 −0.2 修為 +0.2，並加入兩外支同值 −1.4、中央支高出 1.6 的檢查；修訂後 83 項核對通過。圖說分隔符及 j^\ast 經 KaTeX 檢查。Regularization 95 項核對包含所有 16 遮罩的精確期望梯度、三步 Adam/AdamW 狀態、None 與零梯度分支及逐方向 early-stopping 等效係數。

兩份正式稿相對最後 draft 僅 status 變成 ready；此比較已在 render-check 記錄。瀏覽器驗收後另移除五個題目欄位中的 literal code 標籤，數學、答案與選項保持相同，差異見 .qa/math-activation-regularization-quiz-markup-cleanup.json。舊 regularization 六個 anchors 全保留。

## 交叉覆核

- activation-functions：sources/notes/root-activation-functions-peer-20261110.md；SHA-256 5659dc0154eb3c37ea321a54eb421ad028ec9154160b6918c92c1623be026a26。
- regularization-dropout：sources/notes/root-regularization-dropout-peer-20261110.md；SHA-256 3367d3203758c2387940282547f36716d67020af4664aaea17ddb7b68454773d。

結構化逐段紀錄：sources/notes/author-math-regularization-source-read-20261110.json
