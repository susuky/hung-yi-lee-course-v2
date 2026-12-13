# 學習紀錄與 CourseHub 接入

這份介面由本專案提供，適用於同來源的 CourseHub 頁面或本頁擴充。跨來源與不同裝置可用「我的筆記」的 JSON 匯出／匯入。

## 本頁 API

`window.HyleeStudy.version` 為 `2`。

```js
// 取得可攜的完整學習紀錄。
const snapshot = window.HyleeStudy.exportState();
// 合併 v1/v2 匯出檔，回傳衝突數與是否成功儲存。
const result = window.HyleeStudy.importState(snapshot);
// 只讀取進度摘要。
const progress = window.HyleeStudy.getProgress();
```

`getProgress()` 回傳 `readLessons`, `completedUnits`, `answered`, `correct`, `mastered`, `due`, `updatedAt`。`mastered` 是至少兩個有效到期日回想正確的題數；`readLessons` 是使用者標記讀完或已讀完所有單元的篇數。

```js
document.addEventListener('hylee:study-change', event => {
  // 事件只通知版本與目前講義，完整內容按需讀取。
  const progress = window.HyleeStudy.getProgress();
  updateCourseHubProgress(progress);
});
```

`hylee:study-change` 僅在成功寫入瀏覽器儲存空間後發出。`hylee:ready` 表示本頁 API 已可使用。這些事件不會發送網路請求。

## URL

- 講義：`#/lesson/<lessonId>`
- 段落：`#/lesson/<lessonId>?section=<sectionId>`
- 單元：`#/lesson/<lessonId>?unit=<unitId>`
- 帶路線閱讀：`#/lesson/<lessonId>?route=<routeId>&unit=<unitId>`
- 題目：`#/practice/<lessonId>?exercise=<零起算題號>&view=new`
- 複習：`#/review`；待加強：`#/review?view=weak`
- 路線挑戰：`#/challenges?route=<routeId>`

## 資料

瀏覽器 key 延用 `hylee-study-notes-v1`，內容格式升級為 `version: 2`。舊筆記、完成標記與閱讀位置在首次載入時直接保留。

- `notes`、`sectionNotes`：整篇與段落筆記。
- `noteVersions`、`sectionNoteVersions`：每筆筆記的編輯版本。接續編輯自動合併，同時編輯保留兩個版本。
- `bookmarks`、`highlights`：段落書籤與摘錄。取消／刪除保存時間戳，跨分頁可同步。
- `units`、`completed`、`positions`：單元、整篇與閱讀位置。
- `attempts`：每題選項、正誤、每次時間、完整歷史與下次複習日。
- `challenges`：實作證據、規準自評與客觀題組的答案及驗證紀錄。
- `preferences`：每日時間與學習路線。
- `noteConflicts`：匯入或同時修改產生的兩個筆記版本；在「我的筆記」選擇保留兩份或指定版本。

匯入採合併，作答歷史去除完全重複的紀錄，筆記文字衝突會留存兩個版本供使用者選擇。題目識別採明確 id 或原題完整文字與段落。

## 實作挑戰的備份合併

各挑戰的 `transferCheck.variant` 是目前顯示的題組；`transferCheck.cases` 以零起算題組編號保存紀錄：

| 欄位 | 用途 |
| --- | --- |
| `values` | 每個答案欄位的原始輸入文字 |
| `at`、`valueUpdated` | 題組及各欄位的最後修改時間 |
| `checked`、`results` | 目前整組答案是否已核對、各欄位核對結果 |
| `attempts`、`firstPassAttempt` | 核對次數與首次通過的次數 |

跨裝置匯入與跨分頁同步逐題組、逐欄位合併。未填寫的空白不覆蓋另一份已填答案；刻意清空或改成錯誤答案時，保留較新的修改。不同題組的完成成果各自保留，重複匯入維持原有核對次數。

只有與最新已核對答案完全一致的整組輸入才保留 `checked`；由兩份紀錄補成的新答案組需再按「核對答案」。修改已通過的答案也會取消當前通過狀態，首次通過的歷史仍保留。表單保存只寫入實際編輯的欄位，其他欄位沿用已合併的最新資料。

既有 v2 備份沿用原格式；缺少題組修改時間時，依原挑戰紀錄時間接入。合併流程位於 `assets/ui/study-engine.js`，題目計算與表單保存位於 `assets/ui/challenge-checks.js`。回歸執行 `node tools/tests/challenge_sync_verify.js`，涵蓋雙裝置不同題組、互補欄位、舊備份、重複匯入、修改／清空及舊分頁保存。
