# Generalization Capability 2018 完整互審

**結果：通過。** 草稿、六段來源、題解、圖與 Notebook 的修正已同步；正式網站與 UI 由 root 整合。

## 閱讀範圍

60 節與 60 題的選項、答案、題解逐一讀完；35 格 Notebook 的程式與重新執行輸出全文讀完。原片 1,537.594 秒、53 段 ASR 全讀。官方 14 頁 PDF、14 張 PPT 與 6 則 speaker notes，以及 HW1-3 的 30 頁 PDF 與 30 張 PPT 全讀。

七篇原論文共 118 頁（正文、附錄、參考資料皆含）：Neyshabur 2015 的 1412.6614v4（9 頁）、Zhang 2017 的 1611.03530v2（15 頁）、Poggio 2018 的 1801.00173v2（36 頁）、Neyshabur 2017 的 1706.08947v2（19 頁）、Canziani 2017 的 1605.07678v4（7 頁）、Novak 2018 的 1802.08760v1（20 頁）、Wu 2017 的 1706.10239v2（12 頁）。

## 獨立數值

以自己的 NumPy 前向、softmax/CE、反向傳播及 Adam 第一步計算；重新產生取樣、標籤與批次 tape，沒有 import 作者模組。39 個模型、495 個保存點，共 5,445,000 筆 train/test 前向；最終 429,000 筆 logits／分類、39 次初始化與第一步梯度／Adam、各彙總與手算機制均核對。

共 **5,127 groups／28,129,324 values** 通過，最大絕對差 **1.4210854715202004e−13**。36 組主訓練的 72,000 次更新維持原結果。

固定有限集合界、有限樣本反轉機率、VC 三點八標記與四點 XOR、7 點共享投影 ReLU 插值、參數公式、CE 機率幾何平均、logit 倍率例子及線性零空間解均核過。寬度 12→16 的單次 test 回落、64→128 平均 CE 上升，以及寬度 4 的訓練差異全部保留。

## 實質修正

- Notebook cell30 原先重新載入舊結果，會覆蓋 cell28 剛訓練的 fresh。已刪除，builder 與視覺更新 helper 同步；完整 Notebook 重新執行 35 格／17 個程式格，1,500 次新種子更新。81 個 checkpoint/final arrays 與先前結果相同，三個 fresh 結果均等於本次個別輸出。
- 「訓練時間四分之一」改為更新次數四分之一。
- seed 比較明寫同時改變初始化與批次順序；學習過程對齊保存的 epoch。
- CE 下降改寫成正確類別機率的幾何平均上升，題 43 與解說同步。
- Neyshabur 2015 p2 footnote2：margin 11 是平滑平方尾端的起點；所有錯誤類別 margin 至少 13 才讓修改後 loss 為零。正文與 part05 已改。
- Wu 高振盪曲線的 construction 指向 p7；特定理論條件指向 p5–6。
- 405 秒 alt 對準馬、鹿照片與黑點；1,200 秒的差距線改寫黃色星號連線。
- 未啟動 ReLU 圖標題改成各保存點對 1,000 張圖的統計；平均／範圍圖明寫陰影最小值到最大值。分析程式與兩張圖同步，資料和尺寸不變。

## 原圖與來源條件

62 張採用圖、17 張本次 Notebook PNG 均逐張以原尺寸開啟。另看 26 張重要論文頁（其中 3 張也是正文採用圖）與 4 張額外作業公式頁，合計 106 個不同圖片檔。完整 view job 證據在 peer-native-review.json。

Poggio Figure5 的 CE 與 Figure6 的 classification error 分開解讀；Figure18 是另一個 2,000 樣本平方損失實驗。Neyshabur 的 validation early stopping、單隱藏層／BN 條件、Novak 的 2,160 種成功設定、Canziani 的泡泡面積與單張裁切，以及 Wu 的人工攻擊目標都與原頁對上。

原文的數學缺口留在 peer JSON：Poggio 的退化點與 Hartman–Grobman 條件、p16 的漏 inverse；Novak A3 省掉 Jacobian 交叉項與其後近似假設；Wu 的 CLT 形式與局部曲率到吸引盆的推論。講義採用的實驗、定義與線性算例逐項成立；Novak 的交叉項另交 Indicator 用明確反例與完整 Jacobian 算式處理。

## 最終檢查

draft 與六個 parts 的 sections／exercises 完全同步。所有本地圖片／來源連結存在，圖片尺寸對上；KaTeX 嚴格模式及修改過程式語法通過。完整數字見 peer-final-qa.json。handoff 已標記 peer passed，待 root 整合頁面與桌機／手機操作。
