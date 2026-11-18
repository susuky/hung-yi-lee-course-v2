# 模仿學習：完整來源閱讀與製作紀錄
日期：2026-11-10；作者：math_lessons。

## 閱讀完成範圍
影片 9H3ShV57lHs 全片 28:19.956，747 段作者英文字幕以 1–260、261–510、511–747 三批逐段讀完，包含片尾問答。字幕末端 1700.1 秒，容器 1699.9561 秒。共享 drl_v5 的 64 頁已讀，本批重新逐頁讀 52–64。

完整分段 coverage、檔案 SHA、primary 頁碼及來源精確化寫於 author-math-imitation-learning-source-read-20261110.json。

## 原片影像
抽取 32 個候選時間點，四張 contact sheets 全看過；採用 18 張皆逐張完整尺寸顯示檢視。原片 960×720，輸出 1280×960，影像為放大匯出。BC 的正常／偏移路線、IRL 閉環、GCL 兩組不同人類示範／自主執行與 RIG 全圖，各按教學機制保留。

七張機器人原幀中特別核對 Demo 編號、手部引導、目標槽位／杯位、直接 q 控制器與 minimizing learned cost。影片 20%／68% 與論文兩杯位平均 10%／34% 分別寫明，未推定兩者差異原因。完整採捨在 author-math-imitation-learning-frame-review-20261110.json。

## Primary 閱讀
- DAgger：正式 PMLR 9 頁 PDF 的第 1–4 頁，Algorithm 3.1 與代價界。
- MaxEnt IRL：原 AAAI PDF 第 1–3 頁，路徑分布與特徵匹配。
- GAIL：正式 NeurIPS PDF 第 1–7 頁，occupancy／JS／Algorithm 1；本篇統一 expert=1。
- GCL：正式 PMLR PDF 第 1–8 頁；§6.2 在第7頁，Table1 在第8頁。
- RIG：正式 NeurIPS PDF 第 1–6 頁，latent representation、fitted prior、goal relabeling。
- Skew-Fit：正式 PMLR PDF 第 1–6 頁；負次方權重與 Algorithm 1 在第4頁。

每篇頁面文字 schema 是 pages:[{page:1,text:...}]，頁碼從1開始。精確路徑和哈希見 author-math-imitation-primary-acquisition.json。

## 數值與圖
math_imitation_examples.py 共482行，20組算例與68項檢查同一次主程序通過。全2063行結果以三批讀完；三張計算圖逐張顯示核對。DAgger訓練有三次從同初始化 fit，首輪240筆、再加48／48筆，測試使用相同20組固定擾動。MaxEnt更新600步，有限GAIL更新800步；所有狀態／動作／checkpoint保存在results。

原主程序 9abe820bc7684c0e90424677a59eaa73，exit0，cursor1361已讀完。實跑與現行程式 SHA 相同，沒有後續純繪圖變更。原片畫面與自建小例子的條件均在正文旁明示。

## 本文驗證
31節、20題；4個Python snippet實際執行通過。HTML解析後400個公式由專案KaTeX逐式渲染，74個內文參照與來源PDF路徑存在，沒有數學定界符／控制字元遺失。20題正確選項已輪替，正解文字及解析保持原意；逐題記錄另存 quiz-check。

最終草稿 SHA 8d478650c633f67e04fcdc0b9aa02bd0c8c7b4df9d457eb82f50186e73db01e9；正式 content/lessons/imitation-learning.json SHA d7013b41270d981a0aa578d8a3aed2e43ded363668a270bdc8268beb16c61090。正式化只將 status 從 draft 改為 ready，逐欄比對通過。渲染／四段片段實跑 process 5397b2330fdc40b7abecd7ace4ebe96b，exit0，cursor738已讀完；render-check 已記錄草稿與正式 SHA。


## 交叉覆核與交付
learning_methods 全文讀完31節20題、482行程式及2063行全部結果，另以保存政策重播、閉式／softmax與次方計算做359項獨立核對，全數通過；3張實算圖與7張原幀、GCL/GAIL/RIG/Skew-Fit指定原文也已核。完整 peer：sources/notes/learning-methods-cross-imitation-learning-20261110.md，SHA 36db90ef01c46b685f4955b562fcc49fedd61029cdd1f3c26d40d999ffb836c0。

依 peer 補入可修改 counts 的 MaxEnt 與 Skew-Fit 獨立片段；主重現程式保留原基準檢查。超寬表格改為700px並保留水平捲動。正式來源完整狀態為 complete，metadata reviewed=true，review_path 指向 structured source-read。本批只收 9H3ShV57lHs，主站路線、共享目錄與UI由root整合。
