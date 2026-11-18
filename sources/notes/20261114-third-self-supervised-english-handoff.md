# 第三批英文 Self-supervised 三部交接

## 可合併的產物

- additions：sources/notes/20261114-third-self-supervised-english-additions.json
- 完整閱讀與59張原幀取捨：sources/notes/20261114-third-self-supervised-english-reading.md
- Notebook：notebooks/20261114-self-supervised-english.ipynb
- 同內容數值程式：experiments/20261114-self-supervised-english.py
- 完整實跑結果：experiments/output/20261114-self-supervised-english/results.json
- 獨立 claim：sources/production/20261114-third-self-supervised-english.json

正式 content、共用目錄、app、CSS、README、PROJECT_NOTES 未修改。本批未開 browser、未 build、未 commit。

## 合併方式

目標僅 self-supervised。按 additions.sections 的順序逐筆插入 insert_after；qa-window-offset-en2021 接在同批 qa-window-budget-en2021 後。保留39節舊正文，合併後52節。新增32題，來源按id追加5個。prerequisites_add 中 attention-basics 去重追加；related_add 追加 bert-three-stories-2022、gpt3-in-context-learning-supplement-2020。

13節分別是：容量換算、NSP主題捷徑、四種頭參數、QA向量梯度、QA輸入預算、QA重疊視窗與座標、平均分數權重、語言位移讀取、causal平行／前綴、固定參數提示例、SimCLR同類負例、塌縮測量、語音多任務探針。

## Catalog 交接

| video ID | 完整字幕 | 原尺寸候選／採用 | 對應 lesson |
|---|---:|---:|---|
| mEcVirwmrkA | 175 cues | 6／2 | self-supervised |
| L-ZQ-6vKOxU | 1934 cues | 39／14 | self-supervised |
| 6sAf24QvJEY | 433 cues | 14／9 | self-supervised |

三支都是2021 English version lecture 18–20；親代理指派時的目錄對應為2022 r008、2021 blocks028–031。三支 creator en-US 字幕均已全讀，合計2542 cues；67頁官方bert_v8課件文字全讀。影片完整下載至sources/video，各為960×720；逐張原尺寸查看59張候選，採25張。互審與正式UI通過後，可在fresh-read catalog中把這三支來源標成已有完整講義，lesson_ids包含self-supervised。本批作者沒有寫共用catalog。

## 已完成的驗收

- 13個code cells順序實跑，execution_count為1–13，無error output；全部stdout與3個實際圖像display outputs保存。
- 三張數值圖已原尺寸查看：QA視窗1440×792、語言位移1440×792、塌縮1440×720。
- QA向量梯度有限差分最大誤差1.70e-10；loss一步1.975111→1.721897。
- 重疊視窗：不重疊涵蓋12/18個長3答案，重疊2涵蓋18/18；打包位置6–8接回原文5–7。
- causal完整batch與逐前綴的16個logits逐項一致，最大差0。
- 12個KaTeX公式全部可render；沒有新增公式專用fallback。
- 76個本地引用均存在；圖片尺寸全部與實體一致；28張圖含25張原幀與3張數值圖。
- 19個表格都有caption、thead、tbody、th scope；外層可鍵盤捲動。
- 13個插入點可依序套用，無重複section id；32題答案索引有效，正文與題解已逐字讀回。

首張補充原幀設eager，其餘lazy。正式頁最前方原有圖片仍由主代理沿現有方式處理。

## 待主代理完成

獨立互審、合併正式content與catalog、build及真實UI窄螢幕／桌機驗收。claim仍是in_progress、reviewed=false，remaining只保留互審與整合UI。
