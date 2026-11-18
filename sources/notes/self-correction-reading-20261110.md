# 自我修正／對比解碼完整閱讀紀錄

日期：2026-11-10  
作者：learning_methods  
正式稿：content/lessons/contrastive-decoding.json、content/lessons/self-correction.json

## 本輪完成範圍

m3i2mk5hs8U 全片（媒體 5261.7 秒、公開創作者字幕至 5261.522 秒），拆成兩篇連續講義：前半約 00:00–40:15 的推論介入由 contrastive-decoding 承接，後半的工作流程、修正訓練、RLVR 與取樣評估由 self-correction 承接。全部 2,658 段字幕與 65 頁官方 PDF 文字已讀完。

- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php
- 原片：https://www.youtube.com/watch?v=m3i2mk5hs8U
- 原片檔：sources/video/m3i2mk5hs8U.mp4，1280×720，31,348,526 bytes。
- 字幕：sources/transcripts/m3i2mk5hs8U.zh-TW.json，creator、zh-TW，SHA-256 1b45d88f77f6a6f026c9293471aee3d2f3ceb63913f0f79f1330a9f3f54233a9。
- PDF：sources/pdf/ml2026-self-correction.pdf，65 頁，SHA-256 2611d674e1e924727bef8d847485c04466ced91b12d2cc348064653e777b2919。
- PDF 文字：sources/text/ml2026-self-correction.json。分批讀取頁1–17、18–35、36–50、51–65；原尺寸另看第21、23、55、56頁以核公式與計數。
- 65 張標準投影片：assets/slides/ml2026-self-correction/page-001.webp 至 page-065.webp，存在性統計為65。
- 來源取得：sources/notes/self-correction-acquisition-20261110.json。

## 字幕分段

下表 cue index 為 0-based、含兩端。每一批都讀到完整輸出，末段覆蓋至最後一個 cue。

| Cue index | 秒數範圍 |
|---|---|
| 0–179 | 0–391.424 |
| 180–379 | 391.424–818.617 |
| 380–579 | 818.617–1221.587 |
| 580–799 | 1221.587–1653.518 |
| 800–999 | 1653.518–2060.825 |
| 1000–1219 | 2060.825–2508.038 |
| 1220–1439 | 2508.038–2895.726 |
| 1440–1659 | 2895.726–3336.933 |
| 1660–1879 | 3336.933–3785.515 |
| 1880–2099 | 3785.515–4192.621 |
| 2100–2319 | 4192.621–4607.836 |
| 2320–2539 | 4607.836–5052.247 |
| 2540–2657 | 5052.247–5261.522 |

## 圖像檢視

scripts/extract_keyframes.py 抽取48候選幀，原 process 0286f7fc431e47dd9b932ad72b9c43ac、exit 0、cursor295。48張皆以原尺寸逐張顯示；採用42張，兩篇各21張。170是未完成動畫；3070與3120、3635與3535、5040與4760重複；4305的反應時間相關圖及5220的尾端插圖未納入本文。逐圖內容、採用位置與理由見 sources/notes/self-correction-frame-review-20261110.json。

三張實算圖也逐張看過：guidance-strength、revision-rounds、pass-at-k。圖片連至本機檔可放大，figcaption另附原片時間碼。

## 原材料與正文的對照

1. 課堂對比式的正分支係數為1+α。兩處口語字幕出現「minus」時，採原圖及論文公式核對。
2. ACG 全名為 Attention-space Contrastive Guidance；LayerCD 的淺／深層分支來自 image encoder。DoLa 是語言模型層間對比。
3. 原始 Contrastive Decoding／DoLa 的 log p−log q 與一般 (1+λ)log p−λlog q 分列；每步排序與跨不同前綴的 beam 分數也各有推導。
4. MTI 方法段沒有沿用前例的 plausibility mask，流程只寫其對比式與選詞。OUTPUT ERROR 的兩個英文詞與實際 tokenizer 長度分列。負分支成本228是共同前綴重算，包含三次3-token suffix時為237；快取共用額外處理9個位置。
5. 2220秒是ω與負提示消融圖；圖說已依原圖改成準確率隨設定的比較。
6. CL／CS 使用前次答案正誤作條件；正文100題四格例子可逐列回算。多輪固定點計算明寫固定條件轉移的設定。
7. GenRM §3.1 以每個輸出token約2P估算；T_s、T_v為生成解答／驗證輸出的長度，輸入prefill另列。V是每候選的驗證軌跡數。Figure1的3.8以個百分點表達。
8. ReVISE 的停止／REFINE偏好與修正答案分成兩階段，訓練目的寫成對準保留／修復；SCoRe介紹新策略產生的新錯誤與on-policy資料。
9. Parity 的64列整體表、五位置各4列的20、共用4列XOR規則都有明確計數約定。
10. Pass@k按各題先算再平均；n=10,c=2,k=3的有限樣本估計枚舉120子集。Answer與CoT判準分開定義。
11. 全序列power sampling使用自建、總和為1的四序列分布[.45,.05,.25,.25]。MH的target、uniform proposal、接受率、4×4轉移矩陣與詳細平衡皆實算。
12. RLVR目標明定x由題目分布D抽樣、y由pθ(.|x)抽樣。兩階段動態文獻只沿其具條件的三動作模型解說。

## 補充論文的實際閱讀範圍

PDF本機頁碼與HTML方法範圍保存於 sources/notes/self-correction-paper-acquisition-20261110.json。CD第2–4頁、DoLa第3–5頁、TruthX第3–5頁、CAD第2頁、VCD第3–4頁、MTI第3–5頁、Confidence/Critique第3–4頁、GenRM第1–4頁；ReVISE v2 §3.1–3.3、SCoRe v2 §4末段/§5.1–5.3、CoT-Pass v2 §3.1/A.3、Power Sampling v1 §3/§4.1–4.3方法段、Two-Stage PDF第1–6頁至§3.2。已下載但未另讀全文的補充PDF保持其取得狀態。

Power Sampling的來源是實際讀取的2510.14901v1 HTML；2506.14245本機PDF對應CoT-Pass來源。來源metadata已按這個對應修正。

## 實驗與原程序

- experiments/contrastive_decoding_examples.py（253行）SHA8686d64c57aea83d32bde838f41799067cb17b4f06e03bd541d554f904a4f50d。原process3c9c1ab674f74da3a83e72a345146b18，exit0、cursor501、輸出讀完；results.json397行SHA5ed5d808a11c94986acfa2d393188adbea6f4e81d9e754a45dbd143790de62cf，24 checks。
- experiments/self_correction_examples.py（313行）SHA900fa5ca20b625f03a3c4e5421feee4f34fe9024c856c9453e0d260050c1ce2f。原processbdcda38cf7d14db7a9bf6bc5b900ace7，exit0、cursor629、輸出讀完；results.json790行SHAb18c51ead5e6b10f7b22b86401c4f8c5e8411e9d881e6f0cd38c932522383e2d，29 checks。
- 兩份playground按順序由原processf873c0cc50224e9ea7f2e65398fe0bd4執行，exit0、cursor5220、has_more=false；stdout完整讀完。
- CD playground40行SHA0a06db1eb94f33d40b08f526fc8fb3acfa9461ed43206f53f256ab7da088fc06，stdout快照experiments/output/contrastive-decoding/playground.json SHAaaddcb5d37d3d092f6590ff29c2cbc222dfa5d9f4ead4a12ae69b58a800b8b69。
- Self playground83行SHA3316b12c328823de2d37bff0ccda15bd0f41af7a939ea8f7a482f1364b713389；output162行SHA3c9dd626783be15348cb14155ca0b5fa4d0e16fc1e03bfe0049ed8a444e59055，4 checks。輸出再按原檔全文讀完。
- 全部57項固定檢查通過。修改參數的操作放到獨立playground；主實驗保留重現數值。

## 交叉覆核與網站檢查

root完整讀CD22節10題、Self28節14題與兩份主helper／主要數值，提出的文字、成本範圍、來源對應及操作修正已納入。root另獨立核四序列MH矩陣。math完整讀兩份主程式與397／790行結果、Self playground83／162行，再以獨立JS、精確cache例及枚舉核數值。正式紀錄：

- sources/notes/math-cross-contrastive-decoding-numerics-20261110.md
- sources/notes/math-cross-self-correction-numerics-20261110.md
- sources/notes/self-correction-peer-acceptance-20261110.md

正式檔scoped驗證以vendored KaTeX實際渲染：CD88式／22圖／86引用；Self141式／23圖／89引用。HTML公式保留、來源存在性與互連皆通過。報告 .qa/contrastive-decoding-render-check-20261110.json、.qa/self-correction-render-check-20261110.json，含實際lesson path與SHA、公式檔path與SHA。

本輪只將m3i2mk5hs8U交為complete。其他原有partial來源及其閱讀範圍維持原狀。正式self-correction保留cycle/equation/feedback/budget/levels及原data-lab。
