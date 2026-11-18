# 位置編碼／長上下文整合摘要

日期：2026-11-10

兩篇 ready，已替換正式 content；保留原有 anchors、metadata 路線與 RoPE lab。

| 講義 | 節數 | 題數 | 原片幀 | 補充圖 | KaTeX 式 |
|---|---:|---:|---:|---:|---:|
| position-encoding | 16 | 10 | 27 | 1 | 292 |
| long-context | 15 | 10 | 15 | 1 | 237 |

## 正式檔案

- content/lessons/position-encoding.json  
  SHA-256: 8e9cbd7f463ddcfee3bf66e2f89274e447cb207f72e6cd7cefecb0b467b0d98d
- content/lessons/long-context.json  
  SHA-256: 7238f3221141440d713626c75548c3011da825d4d79bbcc1ada0d6a19a9eb39a

## 整合資料

- production：sources/production/author-math-position-20261110.json
- acquisition：sources/notes/author-position-acquisition.json
- 全文閱讀／原幀／原論文範圍：sources/notes/author-math-position-read-20261110.md
- root 全文與實驗 peer：sources/notes/author-math-position-peer-20261110.json
- 渲染報告：sources/notes/author-math-position-encoding-render-check.json、sources/notes/author-math-long-context-render-check.json
- 公開字幕取得 metadata：sources/transcripts/Ll-wk8x3G_g.metadata.json，已加入 reviewed=true、review_path、完整閱讀範圍與幀數。
- 原幀 manifest：sources/frames/Ll-wk8x3G_g.json；原圖：assets/frames/Ll-wk8x3G_g/，52 候選全部逐張檢視，42 張不同原幀採用。
- 影片：sources/video/Ll-wk8x3G_g.mp4，1080p，5383 秒。
- 完整既有字幕：sources/transcripts/Ll-wk8x3G_g.zh-TW.json，2,418 段、0.000–5382.744 秒。
- 既有 PDF：sources/pdf/ml2026-pos.pdf，64 頁，sources/text/ml2026-pos.json 與 assets/slides/ml2026-pos/ 沿用。

## 實驗與圖

- experiments/math_position_encoding.py：334 行，13 組計算，實跑 exit 0。
- experiments/output/math-position-encoding/results.json：525 行完整輸出。
- assets/diagrams/position-rope-scores.svg
- assets/diagrams/long-context-frequency-scaling.svg

root 已完整 peer 兩篇正文與全部練習，並逐行核對程式和輸出。位置篇先統一投影矩陣 row convention 後通過；長上下文篇無新增修改項。所有 529 式實際 KaTeX 渲染通過、147 個 HTML 參照存在、數學經 HTML 解析後內容一致。

## 內容重點

位置編碼含完整排列等變性、x+p 四項展開、正弦合角、ALiBi 與 T5 buckets、RoPE 旋轉推導、指定 lag、兩層 causal NoPE、DroPE 訓練脈絡。長上下文含 KV 用量、PI／NTK／YaRN 逐式與數字、YaRN c² 溫度、動態座標與兩層 cache 比較、固定分段函數、LongRoPE 搜尋與分階段延伸、檢索候選數量與評估安排。

原片 1762 秒公式記號修正、4575 秒原圖與補充圖的軸向／倍率、5348 秒 distance to needle 橫軸，均已在對應圖說交代。

## 共享項目

作者未改 shared catalog、data/production、index、routes、app 或共用 build。由 root 合併此作者 production／acquisition，驗收兩篇正式頁面與既有 lab。
