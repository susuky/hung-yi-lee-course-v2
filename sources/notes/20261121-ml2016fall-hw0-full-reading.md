# 2016 Fall HW0：來源閱讀與對照

## 主要來源

- 官方課程頁：[原頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML16.html)，保存檔 [course.html](../html/20261121-ml2016fall-hw0-full/course.html)。已讀全文與 HTML 歷史註解；第 39 行保留 2016/09/23 HW0、`0zXegC` 與 `9QCg5T6iIpM`。
- [完整原片](../video/9QCg5T6iIpM.mp4)：958.380408 秒，960×720。全文以 OpenAI Audio API 的 `gpt-transcribe` 分三段取得：0–365、360–725、720–958.380408 秒，重疊區用來銜接上下文。三段皆已全文閱讀。
- 每 10 秒抽一張，共 96 張候選幀；全部 contact sheets 已讀。作者逐張原尺寸閱讀 21 張，成稿採用其中 20 張；檔案與圖說列在 [figure manifest](20261121-ml2016fall-hw0-full-figures.json)。
- 主投影片短鏈 `https://goo.gl/0zXegC` 回應 404。主稿內容以完整原片的投影片與口述整理；來源記錄沒有把另一本相近年份 HW0 當作本次原稿。
- [PIL 原指定補充 PDF](../pdf/ml2016fall-hw0-pil-reference.pdf) 與 [PowerPoint](../pptx/ml2016fall-hw0-pil-reference.pptx)：`Lvvxh1` 解回 Google Slides `18z60-n4nhOYuQphWX2tEXC6ZTcaqhL_Pg1v-GDVQxJQ`。標題 Intro to PIL_3，7 頁全文、7 張原頁、7 份空附註與全部外連已讀。

## 原片時間與講義

| 原片範圍 | 重要內容 | 主要章節 ID |
|---|---|---|
| 0–110 秒 | HW0 與加選、22:00、隔天08:00／中午、授權碼對照 | historical-enrollment |
| 110–210 秒 | file I/O、現成函式庫、兩題輸出、索引與逗號單列 | file-io、zero-based-column、keep-duplicates、one-output-line |
| 210–250 秒 | 500×11、索引3、原數據與旋轉圖 | original-table、q2-original |
| 250–400 秒 | Q1/Q2參數順序、固定檔名、hw0資料夾、表單／資料短鏈、PNG與語言 | shell-contract、repository-url、language-and-environment |
| 400–570 秒 | 原兩行 shell、參數、編譯、Linux、Python 2/3、NumPy與函式庫問答 | shell-arguments、working-directory、language-and-environment |
| 570–650 秒 | 2016 GitHub學生申請、Request a discount、畫面與口頭時間差異 | github-2016 |
| 650–750 秒 | ML2016私人儲存庫、ML2016TA協作者、SSH網址 | private-and-collaborator、repository-url |
| 750–850 秒 | clone、mkdir hw0、add／commit／push、查看遠端、版本合作 | clone-and-folder、staging-snapshot、push-and-branch |
| 850–958.380408 秒 | Windows VM／Anaconda、Python推薦、PIL、最後問答 | windows-options、pil-read、historical-enrollment |

時間是原片教學區段，沒有補造逐詞時間戳。完整對照另見 [coverage](20261121-ml2016fall-hw0-full-coverage.json)。

## PIL 七頁

| 頁 | 已讀內容 | 講義 |
|---|---|---|
| 1 | Intro to PIL、正確大寫 Image 匯入 | pil-read |
| 2 | 目錄：圖片、PIL、讀圖與寫圖 | pil-read |
| 3 | RGB／RGBA像素與二維位置 | pil-shape |
| 4 | import Image、PIL用途與格式支援 | pil-read |
| 5 | open、size、getdata、getpixel、轉NumPy問題 | pil-read、pil-flat-order |
| 6 | new、putpixel、save | pil-create |
| 7 | 三個延伸閱讀連結 | pil-reference-route |

原片 920 秒把 `image` 印成小寫；指定補充第 1、4 頁及正式 API 都是 `Image`。可執行程式採正確名稱。

## 原資料

`hw0_data.dat` 與 `Lena.png` 來自 [topjohnwu/ML2016](https://github.com/topjohnwu/ML2016/tree/master/hw0) 公開保存本；另一份 silverneko 保存本的全部 5,500 個數值與 262,144 個像素也已逐項對照。原片前數列與保存資料一致。完整來源列在 [data acquisition](20261121-ml2016fall-hw0-full-data-acquisition.json)。

選欄 3 有 500 個值、492 種值，其中 8 種各出現兩次。選欄 10 為 208 個 −1、292 個 +1。影像為 512×512、L 模式。11 欄答案與原像素旋轉均已實際產生。

## 三個原指定外連

1. **Image 手冊**：已取得 2016-09-20 [Archive 原件](https://web.archive.org/web/20160920131153id_/http://effbot.org:80/imagingbook/image.htm)。全文讀 Examples、new、open、convert、getdata、getpixel、load、putdata、putpixel、rotate、save、transpose、format、mode、size，共 15 個 API 段。保存檔在 `sources/html/20261121-ml2016fall-hw0-full/peer/effbot-image-20160920*`。
2. **影像資料結構**：[NTNU 現址](https://web.ntnu.edu.tw/~algo/Image.html)。已讀開頭像素、RGB、alpha、二維資料結構與 `image[y][x]`／`drawPixel(x,y)` 對照。原文其餘影像演算法不列為本篇完整閱讀範圍。
3. **Seety PIL 教學**：[作者保存頁](https://yungyuc.github.io/oldtech/python/python_imaging.html)。已讀全部第 1–6 節與程式。原頁的 `FLIP_TOP_DOWN` 寫法改按正式 API 的 `FLIP_TOP_BOTTOM`；RBG 拼字及 open 依副檔名判斷的舊句，按現行 Pillow 的 RGB 與內容辨識說明。

## 程式實作的文件

- Python 3.12：第7.2節檔案讀寫全文；Sorting HOW TO 的 Basics、Key Functions、Stability。
- Pillow：Tutorial 的 Image class、讀寫、切割合併與幾何變換；Concepts 的 Modes 與 Coordinate system。Pillow 13 的舊 `getdata()` 提示與 `get_flattened_data()` 已在本機實跑觀察。
- GNU Bash 5.3：直接取得官方 release 的 `doc/bashref.texi`，完整讀 Double Quotes、Positional Parameters、Word Splitting、Shell Scripts。原件與四段文字在 `sources/html/20261121-ml2016fall-hw0-full/peer/bash-5.3-reference*`。
- Pro Git：第2.1節的 clone；第2.2節 status／add／staging／diff／commit；第2.5節 remotes／fetch／pull／push。
- GitHub Plans：已讀 Free 個人帳號的 private repository 與 collaborators 條件，和 2016 原片的學生方案畫面分別標示。

## 實作與獨立覆核

13 組固定算例、原 DAT／PNG 全數值、PIL 四個輸出圖與兩個 Shell 入口都已由另一位代理獨立重算。主文 51 節、24 題、13 題詳解、30 張採用圖亦已全文與逐圖對讀。報告以 `20261121-ml2016fall-hw0-independent-` 開頭，保存於同一資料夾。

Notebook 為 43 格／21 格程式／7 張圖，預設完整執行沒有錯誤。改參數後會重讀資料、重算答案與重畫圖，當次輸出位於 `assets/labs/hw0-2016fall/notebook-output/`。
