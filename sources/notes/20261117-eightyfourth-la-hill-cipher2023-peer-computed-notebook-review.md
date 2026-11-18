# 2023 Hill Cipher 獨立互審

狀態：**passed**。原三套保存資料、全部可改參數、新增正文與題目、原始圖說均通過。

## 實際核對範圍

- 42 個外層案例，含匯出子案例共 47 個 session；核對 253 個內層 IPython cell。
- 2,299 組比較、2,853 個比較值。比較值包含數字、字串、布林、輸出型態及檔案內容；其中矩陣數值 252 個。
- 58 次實際保存檔案內容檢查，另核對 ZIP 成員與刊出下載檔。
- 9 組可改實驗、25 個欄位全部換成另一組參數；10 個外層 code cell 實執成功，55 個內層 IPython cell 重新獨立核對，cell error 與 stderr 皆為空。
- 29 段新增正文、12 題完整解答、8 題選擇題全部閱讀。
- 2 個刊出函式直接從 HTML 擷取，在三組官方資料執行 9 次；下載函式另在新 namespace 執行 9 次。
- 26 頁官方 PDF 與 21 張採用原幀，共 47 張原尺寸逐張閱讀，圖說與 alt 全部吻合。

## 獨立計算方法

參考程式使用整數 Gauss–Jordan 模 31 消去，獨立列出官方資料及列／欄對應，沒有引用作者核心計算。保存的 stdout、error、return、執行歷史、匯出來源與真實 ZIP 內容均逐項核對。六行輸入、缺空白行、尾端換行、兩者同時發生、重新定義函式、只印出與真正回傳、錯誤匯出歷史及新參數合成資料均有實際結果。

Must Run 匯出保存完整兩行；clear_output 的函式物件輸出照原始執行呈現。2346 秒的中途下載檔名與 2502 秒的最終三檔樹分別說明。

## 原程序與紀錄

- author_main：f0062660033e405bbe2b3806e1737b48，親讀 actual exit 0。
- author_local_display_update：3ea5d51dcc7747b899095f794a956eae，親讀 actual exit 0。
- author_default_notebook：a05b46af1a2c45609a5883c7ebeb28a2，親讀 actual exit 0。
- author_modified_notebook：782371c7a3a34d5896ba2bfbc7759543，親讀 actual exit 0。
- peer_saved_independent：deb9abe7df0a43a89e337cc8073ab43a，親讀 actual exit 0。
- peer_parameter_execution：6b2642c89129460b9439b6f5bb82f460，親讀 actual exit 0。
- peer_controls_independent：1aa6236e28654b7ba5f63dbace9f3d75，親讀 actual exit 0。
- peer_practice_and_downloads：9da6be87beb5461480de2944be782a31，親讀 actual exit 0。

詳細比較、控制參數與逐張圖片觀察見同 prefix 的 peer-saved-independent、peer-controls、peer-controls-independent、peer-practice-independent、peer-native-review、peer-source-reading、peer-content-review。

沒有未關閉的作者 finding。網站與共享索引由 root 整合。
