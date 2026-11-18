# 正交與對稱矩陣：作者交接

## 成品

- 講義：sources/notes/20261116-fiftyfourth-orthogonal-symmetric2016-lesson.json
- 74 節＝68 主節＋6 組練習。
- 49 張唯一圖片＝14 原影片幀＋9 官方講稿頁＋26 計算圖。
- 24 題選擇題，答案位置各 6 題；36 題開放題都有完整解答。
- Notebook：notebooks/20261116-orthogonal-symmetric2016.ipynb，43 格／21 程式格全執行／19 張嵌入圖。
- 組裝：.qa/20261116-fiftyfourth-orthogonal-symmetric2016-assemble.py。
- 共用 catalog、routes、README、PROJECT_NOTES 未改動；正式整合與網站檢查由 root 接續。

## 來源

官方課表 la2016-spring-t01-r027，2016/05/18，影片 legacy-la2016-spring-t01-r027-1；講稿 la2016-special-matrix-v2 及同名 pptx。

前作者與 root 已完整閱讀 29 PDF 頁、29 PPT 張、4 個實質備註（4、7、8、28）、155 段 ASR、680 候選幀的 23 張接觸表。繼續作者閱讀來源報告及完整數學筆記，重新確認採用的官方補充頁；peer 又逐張核對所有 14 原幀、9 官方頁和圖說。

影片長 5431.168 秒，最後 4324.72–5423.18 秒以口述完成歸納證明，畫面仍停第17頁。講義將全部證明寫出，配第27–28頁與兩張新例分塊計算圖。約4–26分鐘畫面長時間停在同一張保長問題頁，採用原幀保留有意義的揭露狀態，其餘推導以文字與計算圖呈現。

官方補充採用頁：18、19、21、22、23、24、27、28、29。第13頁大綱與第26頁附錄封面未放入正文。PDF第20與23頁的匯出缺項依PPT補全。

## 數值與圖

- 核心：experiments/orthogonal_symmetric2016.py
- 繪圖：experiments/orthogonal_symmetric2016_figures.py
- 主輸出：experiments/output/orthogonal-symmetric-matrices-2016/main/
- 主程序 cd6cf79f57f9410eac0d320738905b87 實際 exit 0。
- 主資料：1807 陣列／26551 保存值，其中1713個精確陣列另存分數、根式；34次RREF／197次列操作／12個新例。
- 主圖：assets/diagrams/orthogonal-symmetric-matrices-2016/manifest.json，26圖。
- 主圖初次生成864e48c228ff482ab466a745041a6058 exit0；中文標題2/8/10/17局部重畫e59fcd26f93d46bfb5a7486715ea2523 exit0；圖5視角與21分數列高局部重畫2f2a45dc3202456780daca13a9bbba25 exit0，peer重新native通過。

## Notebook

完整執行 c748ec4d5e6548199fe5e726912e9cda 實際 exit0，seed73，34.2613秒。主輸出 notebook-seed73/ 有1798陣列／26470保存值、34次RREF／194列操作。9組可調格另存 notebook-custom.npz/json，共85陣列／3355值。

零起算格號與控制：

| 格 | 控制 |
|---|---|
| 1 | SEED；修改後重跑3及後續格 |
| 5 | MATRIX、INPUT |
| 11 | USER_VECTOR、TARGET_AXIS |
| 17 | VECTOR |
| 21 | ROTATION_PAIR |
| 27 | MATRIX_NAME、POWER、VECTOR |
| 29 | ANGLE_DEG、VECTOR |
| 31 | FIRST_AXIS_DEG、SECOND_AXIS_DEG、VECTOR |
| 33 | ANGLE_DEG、DECIMALS、STEPS、VECTOR |
| 35 | PATH_MODE；使用33格產生的路徑 |
| 37 | SYMMETRIC_MATRIX |
| 41 | CASE_NUMBER |

cell31修正兩個角度先各自轉為精確Rational，再相減；預設局部刷新 a1df6501db794bc2b0f29f1376b0db07 實際exit0，先載回其他custom cases，保留它們。cell33針對STEPS=0以marker顯示唯一資料點，93dcf6d49f054c139d0d7a91c85e2a73實際exit0；peer已實際重測與native閱讀。

Notebook在本課程資料夾執行，使用旁邊的核心與圖程式。輸出圖逐張另存 sources/notes/20261116-fiftyfourth-orthogonal-symmetric2016-notebook-outputs/。

## 內容與公式檢查

- 68主節、36全解、24MC已由peer完整逐式閱讀。
- 第33題明寫單位正交特徵基底；第35題證明殘差垂直像空間任意向量。
- 組裝原程序828b354b64a341a1b4f5cc797349b8fa，實際exit0。
- KaTeX原程序9e19d43906b543a08252f629b3ee6b86，實際exit0；1044式，0錯誤、0警告。依瀏覽器文字解碼HTML entities後渲染。
- 結構QA原程序3cc9ecabd0794a40b93f2edc54aa2471，實際exit0。74個唯一章節ID、49個唯一圖片、正確尺寸/alt、第一張eager/high、其餘lazy、30個本地連結、36個details解答、43/21/19 Notebook均通過。

待 root：正式整合；桌面與手機圖文、跳轉與題目互動；課表與共用完成紀錄。
