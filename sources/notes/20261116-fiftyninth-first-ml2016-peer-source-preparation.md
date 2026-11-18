# 機器學習第一堂課：來源閱讀交接

完整資料在同名 JSON。原課30頁PDF/PPT（23非空、13實質備註）、79段ASR、11接觸表、26張原尺寸選幀均已讀。

## 正文要走完的路

郵件 → 次數特徵 → z=wᵀx+b → sigmoid機率 → 門檻；接著用四筆新資料推導Bernoulli/BCE、算出梯度、完成一次更新，再走到多個sigmoid、XOR矛盾與兩隱藏神經元解法。原片最後scalar/vector問答要收進來。

## 已核對的來源細節

- p5與XOR採p≥0.5為yes，邊界一致。
- f′是新函數名字，正文改叫z；p16的0/1要用標籤y說清楚。
- z1.5給p0.817574476，來源0.817是截位。
- 原圖的散點沒有完整資料表；所有新數值資料明寫為教學自訂。
- p24是獨立sigmoid後argmax，輸出和可大於1。
- 坦克軼事的晴陰天在口述與PPT備註互反，正文使用可重現的新背景偏差例子。
- Northeastern7頁、Blei2014F11頁已逐頁文字及原尺寸讀；Blei的公式錯字與凸性敘述已列在JSON。
- LeCun52頁尚未逐頁看圖，Chrupala原連結503；保留閱讀範圍。

## 計算入口

`.qa/20261116-fiftyninth-first-ml2016-source-exact.py`，成果`sources/notes/20261116-fiftyninth-first-ml2016-source-exact-checks.json`：57組、206值，原程序aa730c74af5c4cffa3a8c841cc98e53f實際exit0。

四筆資料零起點、η1：mean BCE由0.69314718056降至0.57407215784。XOR兩隱藏sigmoid、K10：0.007152788、0.992355864、0.992355864、0.007152788。

官方本列無附作業或TA連結，播放器quiz為空。課後題採自行設計，保留完整解答。
