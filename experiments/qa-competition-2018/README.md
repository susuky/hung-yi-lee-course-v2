# 2018 科技大擂台與 DRCD 實作

開啟 20261121-qa-competition2018.ipynb 即可閱讀已執行的算例。
ZIP 內的 data/ 提供官方 DRCD version 1.3 全部三個 split。

## 執行
~~~text
python -m pip install -r requirements.txt
python qa_lab.py --output rerun
~~~
約 50 萬個字元 n-gram 特徵，CPU 即可執行。測試環境的完整一次實驗約 21 秒；耗時隨電腦改變。

## 實驗
先以 8,014 個訓練段落擬合 IDF，比較 char-1、char-2、char-1+2。
在 3,524 題 dev 以平均字元 F1 選 char-1+2，再評估 3,493 題 test。
結果與每題預測在 results/。數值會列出 F1、EM、所選句是否包含人工標記答案。

中文評分依論文的字元袋與忽略標點原則實作，另移除空白，保留大小寫與繁簡字形。每題對全部參考答案取最高 EM/F1。
課程影片的練習題另採 accuracy；影片沒有提供各題權重及簡答給分細則。

## 資料來源
DRCD: https://github.com/DRCKnowledgeTeam/DRCD
原始課程連結: https://github.com/DRCSolutionService/DRCD
2018 原論文: https://arxiv.org/pdf/1806.00920v2
2019 修訂版: https://arxiv.org/pdf/1806.00920v3
題型影片: https://www.youtube.com/watch?v=W0O9L-2Gz3Y
官方原始 README 在 data/README.md。

資料作者：Delta Research Center / DRCKnowledgeTeam，原始文章來自中文維基百科。
官方資料授權：CC BY-SA 3.0，https://creativecommons.org/licenses/by-sa/3.0/
資料 JSON 未修改。實驗輸出中的題目、答案與段落片段保留相同來源署名與授權。
