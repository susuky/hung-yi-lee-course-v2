# QA 第二講完整互審

**通過，可以整合。** 作者最後一輪修正已讀回。獨立數值、完整正文與 72 題、來源、逐張圖像及已執行 Notebook 均完成。

- 講義：`question-answering-advanced-2020`
- 原片：`h_Lptoq8spQ`，完整 150 段 ASR 文字。
- 草稿：`sources/notes/20261114-fifteenth-qa2-2020-lesson.json`
- Reviewer：`/root/fifth_kd_resume`
- 互審完成日期：2026-11-14。

## 讀取範圍

完整讀取 72 節、72 題及所有選項與解釋，24 份來源紀錄，兩支實驗程式、36 格 Notebook（18 格程式，execution counts 1–18，0 errors）。共用官方 QA(v12) 74 頁與 26 份有內容的 PPTX notes 已完整讀取；本片涵蓋官方第 29–68 頁，引用位於後續頁面。影片使用全段 ASR 核讀及原幀檢視。

20 篇原論文全部讀完，共 242 頁：MemN2N 9、Ask Attend Answer 16、R-Net 10、FusionNet 20、BiDAF 13、DCN 14、QANet 16、QAngaroo 16、HotpotQA 12、DROP 11、ReasoNet 9、DFGN 11、Graph 2020v1 5、FlowQA 15、HAM 10、CoQA 18、QuAC 11、Partial-input 6、Feng input reduction 10、VQA-CP 10。逐篇筆記保存在同前綴 `-peer-reading.json`。

全部 49 張採用原幀與 10 張實算圖均以原尺寸逐張看過，圖上的軸向、步驟、數字、文章與問題位置已對照各節 alt、圖說與本文。原幀明細收在 reading 記錄。多跳成功索引 115、失敗索引 116 的兩張實算圖已逐格對照保存 attention 與答案讀值。

## 獨立數值重算

`sources/notes/20261114-fifteenth-qa2-2020-peer-numerics.json`：**2,458 項／8,710,128 個值全部通過，最大絕對差 1.1386392193751815e−5。**

獨立程式重新解析原始 2,000 題 bAbI 文字，重建 episode 切分、詞表、答案類別與各輸入陣列。再以 float64 NumPy 寫位置編碼、時間嵌入、memory softmax、讀值、H 狀態更新及分類器，載入保存參數逐筆 forward，對上三路所有 train/dev/test、兩份初始化模型，以及各跳 attention、keys、values 和中間狀態。

固定實訓結果為：

| 路線 | train 正確 | dev 正確 | test 正確 |
| --- | ---: | ---: | ---: |
| 一跳 | 485/900 | 35/100 | 306/1000 |
| 三跳 | 753/900 | 43/100 | 378/1000 |
| 只看問題 | 196/900 | 23/100 | 190/1000 |

三跳保存權重改推論深度為 1–5 次時，答對數為 223／361／378／330／323；換成另一個 episode 的文章後，原問題與 gold 保持固定，得到 159/1000。案例挑選規則、成功例的 office 路徑，以及失敗例第三跳把權重轉回舊 garden 的 .726961 與最後 garden 機率 .947305 均復現。

機制實算另寫獨立公式：BiDAF／DCN 兩種正規化與 round-trip、21 個直接 energy 更新狀態與梯度、圖的 gather／send 方向、停止決策的路徑機率與解析梯度、scalar GRU、歷史版本加權、DROP 算術與題型先驗改變。停止小例路徑 .2/.4/.4、期望 2.2 次讀取、淨效用 .51；固定先驗規則的 85%→15% 皆一致。

數值重算程式：`.qa/20261114-fifteenth-qa2-2020-peer-numerics.py`。

## 來源與文字修正驗收

已由作者同步原 helper、完整草稿與相關 Notebook 說明，最後 fresh-read 通過：

1. MemN2N 位置編碼定位改為 §4.1 的未編號公式。B 負責起始 query，W 負責最後分類；每跳共用 A、C、時間表與 H。
2. Ask Attend、R-Net、FusionNet、DCN、DFGN、FlowQA 的節號與對應頁碼，以及 partial-input 的結果表 PDF 第 4 頁均已對上。
3. ReasoNet 訓練列舉上限內的停止與答案 episodes，再按機率加權 policy gradient；實驗採用 r/b−1。Algorithm 1 的抽樣推論另述。
4. Flow 小例每回合歸零後的第三回合值改為 .16880（獨立值 .1688045615）。
5. 3925 秒 alt 改成「輸入長度分布」，涵蓋 SNLI；QuAC PDF 第 3 頁標籤改成「對話動作標註」。
6. Notebook 的機制改動流程補上重新載入模組、重算機制／圖、最後保存 replay 的順序。

正文也正確保留 BiDAF end 使用 M₂=BiLSTM(M)、R-Net/FusionNet soft start 與 DCN 暫定 argmax 的不同操作；DFGN 的送出與接收索引、HAM 按歷史答案重新編碼當前問題，以及 frozen／fine-tuned graph ablation 的條件皆已核實。DROP 收題時的基線與重訓 test 結果、partial-input 重新訓練與測試時 input reduction、VQA-CP 各自 train split 與固定規則小例，均有清楚的實驗條件。

## 格式與跟做

`sources/notes/20261114-fifteenth-qa2-2020-peer-format.json` 通過：

- 53 條公式以專案 KaTeX 解析，0 errors；HTML 前後的 display 公式數一致。
- 59 張圖實際尺寸符合標記、alt 齊全，首圖 eager。
- 138 個唯一本文／sources 本機引用皆存在；56 次 PDF 頁引用均在實際頁數內。
- 13 表皆有 caption 與可鍵盤捲動區，2 個 pre 可聚焦。
- 72 題有四個選項、合法答案索引與完整解釋。
- 已執行 Notebook 保存 18 格依序執行與 0 errors；保存權重重播、固定 hop 跟做，以及 600／1200 次重訓入口已核對。

後續正式整合與桌機／手機顯示由 ROOT 接續。
