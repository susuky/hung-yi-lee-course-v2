# 跨年度學習講義內容格式

目標：每篇能獨立閱讀，保留足夠上下文、原圖、推導、可操作實驗與來源。以主題整併年度，新增內容不依影片時間流水帳。所有文字繁中，先講問題與機制；新名詞就近解釋。來源有字幕時讀完完整講解；無公開字幕時可由原音訊轉錄，再逐段對照原幀。sources.read保存實際閱讀範圍，整片完成條件見下方逐片製作進度。

## 檔案

每篇一個 UTF-8 JSON：content/lessons/<id>.json。檔名和id相同、ASCII kebab-case。建置讀取所有 JSON，生成 data/lessons.js（輕量導航索引）、data/lesson-pages/<id>.js（按篇載入的正文）與 data/lesson-search.js（首次全文搜尋載入）。三者皆支援直接開啟 file://。圖檔使用專案相對路徑 assets/slides/... 或 assets/frames/...；不要放本機絕對路徑或外部熱連結作主圖。

## Schema

```json
{
  "id": "kv-cache",
  "title": "KV Cache：生成時哪些計算可以沿用",
  "topic": "推論與架構",
  "summary": "一兩句具體說明這篇學會的事，首頁搜尋結果可用，正文不強制重複。",
  "level": "進階",
  "minutes": 25,
  "prerequisites": ["attention-basics"],
  "routes": ["local-llm"],
  "status": "ready",
  "sources": [
    {
      "id": "ml2026-inference",
      "title": "李宏毅：加快語言模型生成速度",
      "url": "https://...",
      "year": 2026,
      "kind": "video",
      "pdf": "sources/pdf/ml2026-inference.pdf",
      "read": "投影片全部頁面；字幕00:00–結尾"
    }
  ],
  "sections": [
    {
      "id": "problem",
      "title": "生成一個新 token 時，重複計算了什麼",
      "html": "<p>完整連貫解釋...</p><figure><a href=\"assets/slides/.../page-001.webp\"><img src=\"assets/slides/.../page-001.webp\" alt=\"簡短圖像主體\" loading=\"lazy\"></a><figcaption>圖旁說明機制與判斷；來源投影片第X頁。</figcaption></figure>"
    },
    {
      "id": "experiment",
      "title": "試著沿用前文的結果",
      "html": "<p>操作前的背景與需要觀察的結果。</p><div data-lab=\"kv-cache\"></div>"
    }
  ],
  "exercises": [
    {
      "question": "需要推理或操作的具體問題",
      "options": ["選項A","選項B","選項C"],
      "answer": 1,
      "explanation": "具體因果解析，選錯時能知道哪一步想錯。"
    }
  ],
  "related": ["attention-basics"],
  "updated": "2026-11-10"
}
```

### 欄位原則

- status: ready=圖文完成可閱讀；draft=待補。介面不可把draft計入完成講義。
- topic先採「基礎與訓練」「推論與架構」「模型訓練與調整」「Agent與評估」「影像生成」「語音與語言」「深入專題」「數學」。
- routes使用 local-llm / coding-agent / train-small-model / foundations / linear-algebra / generation / speech / reinforcement / circuits / research-engineering，保存內容適用的學習目的。首頁核心跟讀路線的成員與順序集中於 app.js 的 routeGuides.steps；routeDefs.lessonIds 保存路線的完整教材清單，扣除核心後成為延伸內容。核心與延伸各自翻頁；納入核心路線時要檢查前後章節的知識銜接。
- prerequisites/related未存在id建置可略過連結，驗收需列缺漏；不要讓閱讀被未完成先備頁阻擋。
- minutes為閱讀估計，非原影片時長。
- sources須提供原始來源URL；kind區分 video/slides/paper/code/documentation。原創延伸篇使用 origin: original-extension，獨立標示來源與閱讀範圍，不假充原課講解。sources.read只放來源資訊抽屜，不插入正文每段。
- 正文用h3以下小標、p、ul/ol、table、pre/code、details/summary、figure；不要用h1，避免內嵌script/style。
- 公式可先用HTML code與Unicode；有LaTeX時使用 \\( ... \\) 及 \\[ ... \\]，UI作者負責本機渲染支援。
- 正文 HTML 中，公式的 `<`、`>` 寫成 `&lt;`、`&gt;`，例如 `\\(k&lt;r\\)` 與 `\\sum_{i&lt;j}`；HTML 解析後再交給 KaTeX。JSON 文字中的反斜線要跳脫。
- 原圖只使用核對過的頁面或影格；caption對照原圖，說明讀者要追的因果、數字或狀態變化。
- 圖片外層的連結指向本地原圖，原片的秒數連結放在figcaption。點圖或在圖片連結按Enter會放大，放大視窗保留原片入口。
- 外部補充資訊必須有來源，特定年份說法保留年份，作者推測保留推測性質。
- 可加入原創、數學正確的簡單SVG示意（有具體教學用途），不得生成假的實驗曲線。
- 用圖數量由機制、推導與操作步驟決定。遇到動畫、狀態改變或程式走讀，保留前後畫面，圖旁說明它如何推動下一步。
- 章節整併保留獨有推導、反例和例子；來源索引收錄與講義編妥進度分開。

## 共用互動

現有 data-lab：attention / kv-cache / gradient / forgetting / agent-loop / self-correction / rope / streaming-softmax / rank-one-edit / task-vector / diffusion-steps / flow-matching / speech-token / zero-memory / rrf / tensor-shape / projection / pca-direction / svd-rank / meta-initialization。
研究工程互動：research-decision / research-split / research-paired / research-calibration / research-roofline，實作位於 assets/ui/research-labs.js。

插入互動前先提出具體的預測問題，操作後說明應觀察的變化。沒有對應元件時，可用數字練習、可展開的推導或可執行範例。實驗數據需有實際執行來源；固定數學例子則保留公式與可重算的輸入。

## 逐片製作進度

正式製作台帳為 sources/production.json，以 videos、items 各自的唯一 ID 維護。平行編寫的批次資料放系統暫存；完成後合併到正式台帳。

```json
{
  "schema_version": 1,
  "videos": {
    "VIDEO_ID": {
      "status": "complete",
      "lesson_ids": ["lesson-id"],
      "source_read": {
        "complete": true,
        "method": "transcript",
        "path": "sources/trantools/VIDEO_ID.zh-TW.json",
        "range": "00:00–結尾"
      },
      "frames": [
        {"path": "assets/frames/VIDEO_ID/frame-000120.webp", "seconds": 120}
      ],
      "reviewed": true,
      "note": "已涵蓋的主題、推導、操作與問答",
      "remaining": [],
      "updated": "2026-11-10"
    }
  }
}
```

- complete：來源全文或全片音訊已通讀，必要原幀已檢視並用在ready講義中，正文已校閱。
- partial：已有可閱讀講義，保留具體尚待補入的影片內容。
- in_progress：已開始製作，正文尚在編寫。
- pending：已收錄來源，等待製作。
- blocked：來源取得遇到具體阻礙；在note與remaining記錄原因及可接續的入口。
- 沒有逐片紀錄、但已連到ready主題講義的影片，建置預設為partial。
- source_read.path指向實際保存的閱讀來源；本機ASR另存來源類型、模型與完整性，再通讀並核對專有名詞。
- frames逐一列出正文引用的原幀。候選影格清單另存sources/frames/，接觸表放.qa/contact-sheets/。
- 跨年重用同一YouTube影片只計一次總量；各課程保留自己的出現位置。舊站錄影以來源網址納入。
- 講義ready、影片complete、使用者標記讀完，各自使用自己的資料欄位。

課表中的作業或助教單元完成後，在同一production檔加入 `items`，以 `sources/course-outline.json` 中的實際課表ID為key。保留 `status`、`lesson_ids`、`source_read`、`reviewed`、`remaining` 與 `updated`；`source_read.path`指向全文閱讀紀錄，列明音訊、PDF、notebook與實驗的實際範圍。影片紀錄與課表項目各自對應原始來源。

## 原始來源與課表

sources/assignment-code-links.json保存官方課表與作業／助教PDF中的程式、資料與競賽入口，保留URL、課表項ID、PDF頁碼及來源網址。tools/index_assignment_code_links.py可重新建立。

sources/catalog.json保存課程、影片及教材網址；sources/course-outline.json保存逐項課表，包含只有PDF、程式或尚未公開連結的作業與助教補充。課表項目要保留其官方欄位、標題、日期與來源頁。

擷取連結時同時讀有文字的連結與圖示連結；播放清單也從watch網址中的list參數發現。舊年度MP4與錄影頁納入legacy來源。sources/audit相關輸出保留官方首頁課程與各頁來源的核對結果。

## 製作與校閱

內容作者負責全文閱讀、原幀與正文；另一位校閱者核對推導、程式、前後知識與讀感。整合時更新 routeGuides 與 routeDefs，再執行 strict build，檢查新篇的原圖、公式、互動、手機寬度與題目解析。正式來源證據與必要重現資料寫入 sources/notes；一次性 Agent 工作檔、審查報告與截圖放系統暫存，完成後清除。後續工作由製作進度頁的 remaining 接續。
