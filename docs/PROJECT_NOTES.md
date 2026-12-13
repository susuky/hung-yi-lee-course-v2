# 教材維護交接

## 正式資料位置

- 閱讀入口：開啟講義.cmd、index.html 或 Course Hub。
- 講義原稿：content/lessons/；正式實驗、Notebook 及下載附件保留原位。
- 課表與來源：sources/catalog.json、sources/course-outline.json、sources/production.json；保留實際引用的來源證據與原始素材。
- 更新步驟：docs/MAINTENANCE.md；講義格式：CONTENT_SCHEMA.md；製作規則：AGENTS.md。

## 現行建置

- 695 篇講義，4813 個學習單元，28695 張圖片引用，26598 道練習。
- 影片完成 915/923，原課條目完成 1694/1801；缺件與未完成項目以製作進度頁及 docs/source-gaps.md 為準。
- 更新後使用專案 Python 3.12 環境執行 tools/build_site.py --strict，再執行 tools/tests/source_refresh_verify.py 與 tools/tests/curriculum_verify.py。
- 一次性製作腳本、舊草稿與審查副本不作為新教材更新的入口；以正式原稿和來源索引接續，驗收輸出放系統暫存。
