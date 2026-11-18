# Deep Network Expressivity 2018：完整互審

狀態：通過。審稿者：/root/resume_gated_rnn18。

## 閱讀範圍

逐段讀完 1,183 段發布者字幕與 29 段補轉錄、55 頁官方 PDF、54 張 PPT 與 5 段講者筆記、32 頁 HW1-1、7 篇論文共 130 頁（含附錄）。正文 80 節、24 題互動題、48 題開放題與全部題解已完整核對。4 支實驗程式和 Notebook 35 格全文、文字輸出已讀。

## 圖像

64 張採用圖片、8 張額外關鍵來源頁與 13 張 Notebook PNG 均逐張以原檔開啟。每張路徑、工具 request_id、具體觀察保存在 20261114-twentieth-deep-expressivity2018-peer-native-review.json。圖說與畫面、數值、曲線標籤一致。

## 獨立數值

3,355 組、26,425,840 個數值，最大絕對差 1.9340711844506586e-5，全部通過。用獨立 NumPy 實作，未 import 作者程式，未重訓。核對 18 組 first update、12 組主／Notebook 的全 epoch validation 與選模、全部 selected／final validation/test、6 組單層訓練的 selected 指標，以及 60 組擾動、144 組軌跡、18 組精確輸入線區間。這份核對沒有逐步重播全部 43,212 次訓練更新。

主 MNIST 同參數實驗保留一層平均準確率較高的結果；小資料 Notebook 設定則保留四層較好的結果。單層訓練的 accuracy 與 cross entropy 排序相反，正文已有對照。

## 已修訂

- 開放題 1 明列 ReLU(x+1)、ReLU(x)、ReLU(x−2)，讓 000、100、110、111 的開關順序有明確條件。
- HW1-1 第 13 頁圖說與 alt 改為各對模型參數「接近」，並指出黃／紅、綠／紫配對。
- HW1-1 第 12 頁 alt 改成以 loss／accuracy 呈現訓練過程，對準投影片實際要求。

已同步 draft、開放題原檔、part04、selected-assets 與 native-review；Notebook 沒有同題或同圖說。訓練權重和輸出維持原值。fresh 檢查確認 parts 加題庫等於正式待整合 draft，互動題原檔一致。

## 來源重點

Montufar 與 Serra 的寬度條件、Raghu 的 tanh／hardtanh 圖別均以原頁核對。Yarotsky v3 第 9 頁的 M²/8 前因子，代入精確平方會得到 xy/16；本文與 Notebook 已用正確 2M²，推導和實算相符。

接下來由 root 整合並驗收桌機／手機畫面。
