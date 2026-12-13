# 2017 Fall Recursive：閱讀與成品記錄

原課：陳縕儂 Vivian，Lecture 3，2017-10-05 Thursday video vhPupQy9xSs。官方課表列 2017-10-02／10-05。

全片 2551.338957 秒，八段 Audio API gpt-transcribe 全文閱讀，2020–2080 秒補段也已閱讀。官稿 48 頁全部圖文讀取。128 張每 20 秒幀與 28 張動畫／矩陣加密幀均透過 contact sheets 全覽；38 張候選入文原幀逐張原尺寸看，實際入文 37 張。兩張實驗 PNG 與 Notebook 內嵌訓練圖均已原尺寸看。

## 內容

43 節、20 題選擇題、15 題完整題解。國家與出生地片語、貓坐墊完整五次合併、recursion、PP attachment、指涉、局部向量與評分、greedy 及全樹搜尋、BTS 三條規則、數值梯度、untied/CVG/PCFG、交叉熵、結構化 margin、MV-RNN、RNTN、語言／影像／paraphrase／SST 與課尾 demo 都有對應段落。

逐頁、逐段 STT 與每張入文圖的映射見 recursive-coverage.json。

## 指定閱讀與原始論文

- CVG 2013：11 頁全文。margin §3.2、untied §3.3、搜尋 §3.4、訓練 §3.5。
- Subgradient 2007：8 頁全文。結構化 margin、最嚴重違反者與線性理論條件。
- RNTN 2013：12 頁全文。tensor 切片、BTS、SST、各種評估分母、否定範圍。
- MV-RNN 2012：11 頁全文。Ba/Ab、父矩陣線性式、低秩加對角。
- Scene parsing 2011：8 頁全文。整樹分數相加、影像相鄰區域與正確樹集合。
- Paraphrase 2011：9 頁全文。unfolding reconstruction、全節點距離、dynamic min-pooling 與分類。

## 數值成品

程式 experiments/fall2017_recursive_structure.py。結果 experiments/output/fall2017-recursive-structure/summary.json。
Notebook notebooks/20261121-fall2017-recursive-structure.ipynb：48 格、16 程式格全部執行、0 error。所有輸出文字已讀，內嵌圖已看；重新計算的分類梯度、MV/RNTN 父向量、五樹分數及 300 次訓練結果，與保存結果的最大差皆為 0。

Notebook 執行記錄及更完整數值見 recursive-notebook-run.json、recursive-notebook-metrics.json。

## 與既有篇目的分工

既有 recursive-network-2018 包含李宏毅的另一堂課、Tree-LSTM 及真實 SST 六路線實驗。本篇完整處理陳縕儂 2017 秋季這部 42 分鐘來源，增加語法解析、CVG 與結構化訓練；實際 SST 訓練沿既有 Notebook 連結接續。

草稿、資料、Notebook、coverage 均位於專案；canonical lesson、catalog、app、production 與全域 build 交由 root 整合。
