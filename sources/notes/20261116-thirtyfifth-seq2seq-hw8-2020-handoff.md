# 2020 HW8 Seq2seq 作者交接

正式 lesson ID：seq2seq-hw8-2020  
原課列：ml2020-spring-t01-r012-assignment  
影片：-g6eg7Pv8uA（992.734 秒）

## 完成內容

64 節：56 節正文、8 組練習。24 題互動選擇＋48 題開放題，均附解答。
39 張獨立正文圖：13 張原片、3 張官方 PDF、23 張實算圖。
Notebook 39 格／19 個程式格／16 張 PNG，實際執行完成、0 errors。

權威草稿：sources/notes/20261116-thirtyfifth-seq2seq-hw8-2020-lesson.json  
分稿：同BASE-part01.json 至 part08.json  
題庫：同BASE-exercises.json、open-exercises.json  
完整檔案與來源清單：同BASE-handoff.json

## 實際訓練與結果

18 組主模型＝6 路線×3 seeds，每組8輪、1,128次更新；共20,304次。
Notebook另跑seed73的兩組6,000句／四輪模型，共376次。
總計20組模型、20,680次optimizer更新，所有原process已觀察actual exit0。
每輪權重、全部dev預測、完整首步、所有資料排列與teacher coin、selected/final dev/test、最末Adam moments均保存。

主test mean sentence BLEU-1：固定context .339672、attention teacher .351002、attention self .339707、
linear .355748、exponential .353643、inverse .353223。
主Q1三seed均teacher較高；Notebook短預算則self .213400高於teacher .193395。
Beam K1到K8平均log probability提高，句長6.4030降到5.4461，BLEU .351002降到.317169；
三個seed均由dev選到K1。dev row10有完整逐詞案例，並保留實際內容錯誤。
原始reference與ID還原reference另列兩套BLEU，譯文固定。

## 來源範圍

完整33段ASR、27頁PDF、27張PPT；notes XML已查，0實質speaker notes。
原始Colab60格／26 code與四張引用圖；3支資料前處理及完整報告模板。
6篇原論文共62頁全文，加16張關鍵原頁。
原影片20張全幅原幀已native，13張正文裁圖保留原始全幅與時間連結。
完整紀錄：同BASE-reading.json、native-review.json、selected-assets.json。

重點來源對照：影片的舊測試指令只有data directory；更新PDF增加output path與prediction-only文字檔。
原Colab的50格padding產生49次decoder呼叫；EOS結束文字，原固定迴圈繼續。
本篇additive attention用舊hidden先讀context，再更新GRU；原課Luong圖先取得當步hidden。
原BLEU是mean sentence BLEU-1，reference先經字典；另保存raw-reference對照。

## 驗證與交接

作者QA已passed：64節／72題／39圖，102本機引用、24來源檔、24可聚焦表格、6可聚焦pre。
35個數式經HTML解析後以實際KaTeX渲染，0 error／0 warning。
全部39正文圖＋16Notebook圖均已逐張原尺寸閱讀。
作者QA：同BASE-author-qa.json；公式：同BASE-katex-check.json。
Root獨立核算報告：同BASE-root-numerical-review.json；root原圖：同BASE-root-native-review.json。
Transfer來源：同BASE-peer-source-review.json；analysis互審另由Transfer收尾。
正式canonical狀態以handoff.json與root最後peer報告為準。

Notebook：notebooks/20261116-seq2seq-hw8-2020.ipynb  
主程式：experiments/seq2seq_hw8_2020.py  
推論：experiments/seq2seq_hw8_2020_decode.py  
資料／所有輸出：experiments/output/seq2seq-hw8-2020/  
完整保存格式：sources/notes/20261116-thirtyfifth-seq2seq-hw8-2020-peer-data-guide.md

所有共享app、catalog、route及正式lesson由root整合。此後從最新draft與parts修訂，原訓練與Notebook輸出保留。
