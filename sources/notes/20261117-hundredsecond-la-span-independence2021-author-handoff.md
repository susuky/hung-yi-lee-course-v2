# 第 102 批交接：線性組合、Span 與相依

四支影片已完整閱讀，共 172 段 ASR；38 頁 PDF、38 張 PPT 與 21 則備註全讀。833 張候選幀、28 張接觸表與最終採用的 30 張原幀皆已核對。另加入官方 PDF 第 11 頁，合計 31 張來源圖片。

與五篇既有講義的 306 節、300 題比對後，這批擴充四篇講義的 21 個既有段落，沿用完整題解與既有可改參數 Notebook。

| 講義 | 節數 | 圖片 | 題數 |
|---|---:|---:|---:|
| span-linear-combinations-2016 | 62 | 59 → 68 | 60 |
| linear-combinations-span-exercises-2021 | 64 | 54 → 59 | 60 |
| linear-independence-solutions-2016 | 65 | 64 → 80 | 60 |
| linear-combination-systems-2021 | 69 | 91 → 92 | 60 |

兩處來源說明已補正。Independent 第 6 頁的分數下標，依老師 13:21–14:18 的口述改為統一除以選中的非零係數。Combination 第 11 頁底部的箭頭在比較正向與反向推論；舊講義把它讀成沿用前例的錯句，現在已改為解釋這個例子如何否定反向推論。

候選：sources/notes/20261117-hundredsecond-la-span-independence2021-full-candidate.json（lessons 陣列）。
差異：sources/notes/20261117-hundredsecond-la-span-independence2021-additions.json 與 -separate-existing-patches.json。
圖說：sources/notes/20261117-hundredsecond-la-span-independence2021-figure-manifest.json。
完整來源紀錄：sources/notes/20261117-hundredsecond-la-span-independence2021-source-reading.json、-source-evidence.json、-source-comparison.json。

公式檢查 actual 948c6c222151487eb0a71470e1a5bd83 exit 0，四篇 3,416 條公式全部通過。HTML／圖片檢查 actual 12c0fedb2b4348c0b17b8e7551e76925 exit 0，31 圖都有實際尺寸、alt 與 figcaption，新增長公式可鍵盤捲動。

整合與收尾腳本已準備，尚未執行：
- .qa/20261117-hundredsecond-root-integrate.py
- .qa/20261117-hundredsecond-root-finalize.py

兩支腳本以 fresh 正式章與 shared sources 操作，保留101及其他已完成批次。四個 active 影片 owner 與51課表列都在本批 claim；舊紀錄完整保存在原檔 resumed_videos／resumed_items。

獨立 peer 由 continue96_author_resume 接手；root 接正式頁八個桌機／手機檢查、兩條路線與51列課表。
