# 143：2019 Hill Cipher 交接

目標章：hill-cipher-homework-2021。

既有 93 節、80 圖、48 題詳解與 32 題選擇題完整保留。本批補 3 段來源與操作對照、2 張來源卡，並延長既有同一程式庫的來源說明；新增章節、題目、圖片、Notebook 與教學程式均為 0。

## 讀過與算過的內容

2019 原 Notebook 的 15 格／8 程式格、四個原始 Python 檔及所有留存文字已讀完。既有 93 節、80 題、6 本合計 152 格 Notebook 與 22 張相關原生圖均已讀。四個原程式檔與既有 2021 保存檔逐位元組相同。2019 試算區的 IS_THAT_W 與講義已算好的例子相同；原最後一格讀回 plain，新增文字將此資料流接到既有 decode。

原 main.py 配現成完整 P1/P2，以原 Notebook 值和另一組已知範例值各跑一次，均實際產生正確四行答案。數學與原介面合計 29 項通過。source-reading 與 numeric 保存所有具體參數與結果；相容性測資標示為本次組合的驗證用輸入。

## 可直接合併的檔案

- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-additions.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-full-candidates.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-content-payload.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-materials.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-source-reading.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-source-comparison.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-numeric.json
- sources/notes/20261118-hundredfortythird-la-hill-cipher2019-author-qa.json

3 個增補位置：official-files、official-notebook-example、historical-course-notes。course entry 使用 official-notebook-example。source_read_appends 應接在 la2021-hill-cipher-repository 原 read 後面，原卡全文保留。

## 執行結果

- 原 main 與 playground：b92eec37f6fd461ea55befbe979722ac；觀察 7a310a4ceeca4200a99d66beea6b3d38，actual exit 0，29 checks。
- fresh candidate：059031cf499b4f6788df2ecb9010109c，actual exit 0。
- 作者保留與連結 QA：87085165ec874afe90b27e07ad6c0de4，actual exit 0，160 checks；新增公式 0。

2019 課表在 10/23 公布 HW2，11/22 截止。現有課程資料夾中 Notebook 的修改日期是 2020-10-18，程式來源為目前公開 master。這些版本資訊已放在正文與來源卡。兩筆 materials 的 lesson_ids 已補好。
