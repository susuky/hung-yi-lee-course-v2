# 2018 HW0–2 獨立審閱

狀態：**passed**。沒有待修項目。HW3 的原始 view、PDF、PPTX 均為 HTTP 410，保留 blocked；整批 production 仍為 partial。

## 實際閱讀

53 頁 PDF 原生逐頁閱讀，其中 40 頁為官方 PDF、13 頁由官方 HW0 PPTX 經 PowerPoint 匯出。53 張 PPT 與 42 個 notes parts 全文讀完，完整短片 8 段 ASR、3 張採用原幀均已讀。原生共 56 張；新增採圖為其中 9 張原頁與 3 張影片幀。

5 個新節、6 處 append、9 張來源卡、11 個既有承接段全文通過。核心程式與新 Notebook 的 21 格 source、10 格程式及三組文字輸出皆已讀。

## 數學與執行

獨立用整數模消去、排列展開行列式和矩陣乘法重建 Hill Cipher 結果；判環採 Kahn 入度消去。原題與公開函式的 71 個檢查通過。另將 7 組來源數據及三組 Notebook 所有列印矩陣逐項比對，154 次比較、100 個陣列、1,301 個數值均相同。

第三組 Notebook 實際執行 21 格／10 程式格、16 個控制值改動，exit 0。前 3 欄相依的新資料改選第 1、4、5 欄；新明文、新鑰匙、第三欄、七點圖、四次方及巢狀列表都得到獨立預期結果，PEER2018 四行答案檔正確。

實際第三組：231ed83339244de2a9dba6bcaced3682；末次觀察 203790f284bc443da061867402bdf22c，exit 0。

## 候選稿

| 講義 | 節數 | 圖數 | 題數 |
|---|---:|---:|---:|
| course-tools-workshop | 69 | 108 | 94 |
| cycle-detection-homework-2021 | 102 | 103 | 104 |
| hill-cipher-homework-2021 | 93 | 80 | 80 |

259 個舊節、279 張舊圖、278 題完整保留。新節依各自 after_section_id 串接；Hill 三節依序為排字、已知鑰匙解密、已知配對還原鑰匙。83 項候選核對通過，36 個新增公式以 KaTeX renderToString 實際排版，全數通過。

最終候選／KaTeX：b1564ffe467f4e379846c79b8f39c6b1，exit 0。前一個 reviewer 程序在數值比較完成後，因只考慮既有錨點的排序假設而停止；已依實際新節串接規格修正審核腳本，候選正文未改。

詳見同 BASE 的 peer-source-reading、peer-numeric、peer-output-comparison、peer-notebook-third、peer-candidate-review、peer-katex-review 與 peer-review JSON。正式合併與畫面檢查由 root 接續。
