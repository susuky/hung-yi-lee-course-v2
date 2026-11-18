# Batch 22 — 已確認來源與分工

| 作者 | 影片與官方課表 | 原片長度／上傳 | 官方教材 | 預估講義 |
|---|---|---|---|---|
| /root/resume_transfer_peer_rl18 | Computational Graph & Backpropagation / -yhm3WdGFok / mlds2018-spring-t07-r002 | 3654 秒 / 20170320 | mlds2018-graph.pdf、.pptx；35 頁 PDF、35 張 PPT、4 份 notes | 一篇主講義：計算圖、鏈式法則、前向／反向訊息、共享路徑與成本函數；依完整原片補入實際逐節推導與訓練實驗。 |
| /root/resume_gated_rnn18 | Batch Normalization, SELU, Highway Network / _OUaad6JSbU / mlds2018-spring-t07-r003 | 4181 秒 / 20180416 | mlds2018-fordeep.pdf、.pptx；35 頁 PDF、35 張 PPT、17 份 notes | 一篇主講義，分成正規化、SELU 與 Highway 的連續章節；長度約70分鐘，可於完整閱讀後依內容調整。 |
| /root | Tuning Hyperparameters / Learning2learn / c10nxBcSH14 / mlds2018-spring-t07-r004 | 1422 秒 / 20180416 | mlds2018-learn2learn.pdf、.pptx；12 頁 PDF、12 張 PPT、7 份 notes | 一篇主講義；保留課表題名 Learning2learn 與影片題名 Tuning Hyperparameters 的差異，以12頁官稿和全片內容決定超參數學習實驗。 |
| /root/resume_sequence_labeling18 | Attention-based Model / jd9DtlR90ak / mlds2018-spring-t04-r005 | 2140 秒 / 20180416 | mlds2018-attention.pdf、.pptx；22 頁 PDF、22 張 PPT、11 份 notes | 一篇主講義；延續已完成 Seq2seq/Recursive，按完整原片展開 attention-based model 的各項模型與實算。 |

PDF 在 sources/pdf/，PPT 在 sources/pptx/；逐頁文字在 sources/text/mlds2018-{graph,fordeep,learn2learn,attention}.json，PPT 全文與 notes 在同 stem 的 -pptx.json。

三支 2018 影片為官方課表連結的 unlisted 影片，已實取 metadata；四支均無公開字幕。Computational Graph 已完成原片下載並啟動 CUDA ASR，其餘原片由各作者取得。

## 作業與助教來源

四個主題所在課表列都沒有獨立作業連結。以下是同課的練習延伸，按正文需要明確說明關聯：

- mlds2018-hw1-2：sources/pdf/mlds2018-hw1-2.pdf, sources/pptx/mlds2018-hw1-2.pptx；文字 sources/text/mlds2018-hw1-2-pptx.json, sources/text/mlds2018-hw1-2.json
- mlds2018-hw1-1：sources/pdf/mlds2018-hw1-1.pdf；文字 sources/text/mlds2018-hw1-1.json
- mlds2018-hw1-3：sources/pdf/mlds2018-hw1-3.pdf, sources/pptx/mlds2018-hw1-3.pptx；文字 sources/text/mlds2018-hw1-3-pptx.json, sources/text/mlds2018-hw1-3.json
- mlds2018-hw2-1-seq2seq：sources/pdf/mlds2018-hw2-1-seq2seq.pdf；文字 sources/text/mlds2018-hw2-1-seq2seq.json
- mlds2018-hw2-2-chatbot：sources/pdf/mlds2018-hw2-2-chatbot.pdf；文字 sources/text/mlds2018-hw2-2-chatbot.json

Computational Graph 的 2017 課表另列 Optimization (v4).pdf/.pptx，已保存為 sources/{pdf,pptx,text}/mlds2017-optimization-v4，PDF35頁／PPT35張／4notes。原課表日期與影片上傳日期分別保留，錄影日期未由上傳日推定。

完整 URL、metadata、目前 claim 路徑與分工在 20261115-twentysecond-source-inventory-batch22-acquisition-claims.json。
