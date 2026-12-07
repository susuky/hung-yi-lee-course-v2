# Agent Survey 作者檢查

作者稿已完成：63 節、48 題、12 張原論文圖，正文純文字約 2.08 萬字元。完整草稿為 sources/drafts/llm-agent-survey-2023.json。

## 來源與涵蓋

採用 The Rise and Potential of Large Language Model Based Agents: A Survey，arXiv:2309.07864v3，2023-09-19。第 1–48 頁主文與全部圖說完整讀取；第 49–86 頁參考文獻索引 [1]–[675] 已讀。課程來源核對 2024 官方 4/12 教材列，Extra Materials 題名與網址相符。

正文依背景、三模組、單一／多代理／人機互動、Agent 社會、評估與開放問題展開。每節有原文頁碼連結，原圖都有圖號與頁碼。coverage-map.json 保存逐節對照。

## 目視與數值

12 張原圖所在頁、12 張最終裁切圖、8 張全書接觸表均已原生檢視。圖 7 與圖 10 延伸下緣後再讀回，標籤與圖示完整。圖片附尺寸、alt、圖說與原文連結。

五組講義自設算例已用 Python 計算並讀回：attention 配對數、記憶排序、成功率與模型呼叫、信心校準、群體訊息數。原文 AlphaBlock 的 35 個高階任務、九位模擬法官與圖 10 的 5/10 評分已對照來源。48 題正確答案文字與說明已讀回。

## 已處理的細節

原文 p.14 把 dense self-attention 的長度成本寫成 exponentially。講義直接推導 n×n 配對與二次成長，範圍限定在該計算項。

WorldScope 的 Internet 層明確寫成網際網路規模的文字；序列長度使用 token。原圖中的不同視覺架構分開描述，HuBERT 和 AST 的接法也保留差異。概念示意、作者對未來的討論與講義自設例子都有對應語境。

## 交叉審讀

作者檢查未留待修項。獨立 peer 由 explainable2020_continue 接續，報告預定 .qa/peer-llm-agent-survey-2023.json。

獨立審讀提出的22張表格操作問題已修：加入具名可聚焦捲動區、table名稱與欄位表頭scope；parts、builder與草稿同步，22/22讀回符合。
