# Modern Web Guidance 使用紀錄

- 執行日期：2026-11-16。
- 查詢：`npx.cmd -y modern-web-guidance@latest search "responsive lesson figures" --skill-version 2026_11_09-5bcc021b`；原進程 cac19d9e31e04f90bab2d4fd3747a701，exit 0。
- 取回 `html,responsive-table`；原進程 9c5ee792f2474f419533c629c23be146，exit 0。
- 完整讀取555行、25.3KB指引；原進程6830ecb20e074e3786c2868b094dfac3，exit 0。

本篇套用：
- 指引：specify `width` and `height` on all `<img>` tags。46張圖均有實際尺寸、獨立alt及figcaption。
- 第一張原幀eager並設fetchpriority high，後續45張圖lazy。
- 完整解答使用原生details/summary；summary是第一個子元素，文字為「完整解答」。
- 正文與練習沿用現有講義版型；root進行正式頁面的桌面與手機檢視。

本篇使用video-to-illustrated-lesson與im-human。原影片共193候選幀、7張接觸表，選入22張原幀；另製24張直接讀取已保存計算陣列的圖。口述Cauchy–Schwarz證明逐步寫入正文，字幕與圖說依實際畫面區分。
