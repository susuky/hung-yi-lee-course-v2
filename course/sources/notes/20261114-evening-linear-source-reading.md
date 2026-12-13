# 2026-11-14 線性系統、矩陣向量乘法、線性組合：全文閱讀與覆蓋紀錄

## 來源
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/la/2021-fall.php
- Ww3eAfLZjME，777 秒，28 段本機 medium CUDA ASR。
- 6wPSfjwm_qk，755 秒，26 段 ASR。
- OMdCNhJp60M，743 秒，26 段 ASR。
- pZfvmcjIrpE，1130 秒，39 段 ASR。
- 四份官方 PDF 全 28 頁，以及對應 PPTX 的全部文字與備註：5_equation 6頁、8_product 6頁、9_product_property 4頁、11_combination 12頁。
- Transcript：sources/transcripts/<video_id>.asr.json。
- PPTX備註：sources/notes/20261114-evening-linear-pptx.json。
- 2022、2023 官方課表共用此組來源；課表行號由最後整合時逐列匹配。

## 全文逐段覆蓋

| 來源與區間 | 原片的實質內容 | 講義段落 |
|---|---|---|
| Ww3eAfLZjME 0–215 秒 | m 條方程、n 個變數、a_ij、線性系統對應 | equation-indices, linear-system |
| 同片 215–595 秒 | 線性系統反向寫成方程組、e_j、輸入與輸出座標、拆解任意向量 | standard-vectors, decompose-input |
| 同片 595–777 秒 | 先用縮放規則，再用加法規則，重建全部輸出 | decompose-input, recover-matrix |
| 6wPSfjwm_qk 0–225 秒 | row inner product、大小條件、(14,32) 數值例 | shape, row-product |
| 同片 225–520 秒 | column weighted sum 與線性系統、Ax=b | column-product, same-system |
| 同片 520–755 秒 | [[1,4],[-3,2]] 乘 [-2,.5]；row、column 畫圖 | row-geometry, column-geometry |
| OMdCNhJp60M 0–116 秒 | 兩個輸入可配 3×2 或 4×2 矩陣 | shape |
| 同片 116–293 秒 | 三條線性規則、零向量、零矩陣、單位矩陣兩種看法 | distributive, zero-and-identity |
| 同片 293–743 秒 | 所有輸入輸出相同是否 A=B；Ae_j=a_j；n 次基底測試足夠 | column-probe, same-matrix |
| pZfvmcjIrpE 0–120 秒 | 線性組合與係數；-3(1,1)+4(1,3)+(1,-1)=(2,8) | linear-combination |
| 同片 120–469 秒 | Ax 為 columns 線性組合；consistent、非空解集合、有解等價 | coefficients-are-solution |
| 同片 469–584 秒 | 第一例平行 columns，目標在線外，無解 | no-solution |
| 同片 584–882 秒 | 第二例負係數可達目標、二維非平行方向張滿平面、反向命題詢問 | unique-solution, two-directions, infinite-solutions |
| 同片 882–1030 秒 | 三維三個兩兩非平行方向可能共平面；預告 independent | three-directions |
| 同片 1030–1130 秒 | 平行 columns 但目標在線上；整張解分類圖 | infinite-solutions, null-direction, read-the-map |

119 段全文全部讀取。原講者的課堂投票、停頓與重述未逐字重製；各問題的數學條件、原因與例子全部保留。

## 已視讀原畫面
- PDF 28頁，八張來源頁面接觸表逐格視讀。
- 原影片候選幀：Ww3eAfLZjME 9 張；6wPSfjwm_qk 9 張；OMdCNhJp60M 10 張；pZfvmcjIrpE 13 張，共 41 張。六張原片接觸表逐格視讀。
- 初稿嵌入 31 張有對應推理用途的原幀，包含分段動畫，不用同一最終投影片取代所有中間狀態。
- 已查原站格式並取得最高可用源：前三片640×480；線性組合1440×1080，擷取為1280×960。41張同秒原幀全部重新擷取，正文尺寸依實際檔案更新。
- 每張使用中的圖片有原片秒數連結、描述與原始檔案放大連結。

## 原始資料須校正的地方
1. ASR 常把「向量」寫成「項鍊／項量」、column 寫成 color／colour；正文以投影片符號和上下文核對。
2. OMdCNhJp60M：A'' 是 4×2，配 x=(1,-1) 得到 (1,1,1,4)。表格中 columns 數必須讀直向。
3. 6wPSfjwm_qk：第二個 column 是 (4,2)，ASR 某處的「4、負2」不符原幀與原方程。
4. pZfvmcjIrpE：例三 b=(-4,-2)，第二個 column=(6,3)=3(2,1)。PDF 第11頁底部的 “not parallel” 是沿用的錯誤標籤；正文明確依數字指出平行。
5. Ae1=Be1 對應第一個 column 相同；ASR 有一處將第一個誤辨為第二個，正文依公式處理。

## 補充推導的範圍
- 將原片三個線性方程組逐步算完，例二補任意右側 b 的通式。
- 將原片共平面解說補成 e1、e2、e1+e2 的三維座標反例。
- 由兩組解的差推導零空間方向與無限多解；說明原片總圖的 rank/nullity 條件。
- 仿射偏移例子、只測一個輸入會漏掉哪個 column、3×2 的輸入／輸出空間條件，皆為正文標示的跟做補充。
- 精確數值實驗只使用原片或正文標示的計算，不聲稱模型訓練實驗。

## 待完成
- Python 精確計算與19格 Notebook 已實際執行，數值與正文一致；獨立交叉審稿待完成。
- 解析度查詢與最終圖片尺寸。
- strict build、桌面與390px瀏覽器閱讀檢查。
- 最終通過後才把 production 與 lesson 狀態改為 complete/ready。
