# DLHLP 2020 HW2 Voice Conversion — 獨立互審

審查者：fifth_kd_resume  
日期：2026-11-14  
草稿：`sources/notes/20261114-sixth-voiceconversion2020-hw2-lesson.json`

## 結論

**通過**。35 節與 40 題已逐項閱讀，所採用的 19 張影片原幀、4 張實算圖均以原尺寸檢視。獨立數值檢查 57 項全部通過。checkpoint 格式、F0 音框稱呼與圖說文字的修正已納入複查。

## 原始資料核對

- HW2 影片 `qn1Cs_iLbfw`：完整讀取 60 段 medium ASR，約 32:18。採用原幀秒數：10、104、198、246、335、421、520、604、704、831、913、997、1107、1357、1514、1589、1645、1704、1744。
- 官方 PDF：完整讀取 27 頁文字；另以原尺寸核對第 1、14、15、23、25、26、27 頁，並與原影片畫面比對。原片封面 2020.03.25、兩位助教；現行 PDF 封面 2020.08.23，新增 one-shot/AdaIN 延伸。正文已說明兩版。
- 原片 26:29 與現行 PDF 第 23 頁均列出 AE 四個音檔：兩個直接轉換、兩個插值；GAN 測試檔名規則及兩個結果檔名核對一致。
- StarGAN-VC 論文完整 9 頁、2018 disentangled VC 論文完整 6 頁；另核對 one-shot 2019 論文第 3–4 頁的 512-bin mel、24 kHz 與 Griffin–Lim。
- 完整閱讀課程 StarGAN repo 的 model、solver、data_loader、utility、preprocess、main、README；BogiHsu repo 的 model、solver、convert、main、utils、前處理與設定。以目前保存的來源程式核對正文中的函式及設定。
- scikit-learn 官方文件明示 binary LabelBinarizer 回傳 `(n_samples,1)`；本機也實際執行同一例子。

## 數值與原始程式的獨立核對

可重跑檢查程式：`.qa/20261114-hw2-vc-peer-check.py`。輸出：`sources/notes/20261114-sixth-voiceconversion2020-hw2-peer-numerics.json`。

| 項目 | 獨立核對方式 | 結果 |
| --- | --- | --- |
| N=2/4/6 的 G、D、C 參數與形狀 | 逐層 kernel、通道、bias 手算；重建模型 forward | 參數數字全同，輸出有限 |
| 原四語者網路與教材重建版 | 從原 model.py 取出類別，載入相同 state_dict，比較相同輸入 | G、D、C 最大差均為 0 |
| 正確生成分類路徑 | NumPy 手算 softmax、CE 與線性層梯度 | 梯度最大差 4.03e−8；範數差 4.14e−8 |
| 原分類路徑 | 對未參與 `C(x_real)` 的 G 權重求梯度 | `None` |
| 兩類條件 | 真正執行 LabelBinarizer 與明確 one-hot | (2,1) 與 (2,2)，一致 |
| log-F0 轉換 | 用閉式 `0.02 * f0**2` 核對正值音框 | 最大差 2.84e−13 |
| Bogi 原 Decoder 的插值 | 真正建立兩語者 512 維 decoder；對五張表加 forward hook | 七次 lookup，計數 [1,1,1,2,2] |
| 插值端點 | α=0/1 與原 source/target ID 的 decoder 輸出比較 | 最大差均為 0 |
| 插值中點 | 真正 decoder 使用 α=.5 | 輸出 [1,513,64]，所有值有限 |
| 四維五表與 cycle 反例 | 獨立算平均、交換及反向交換 | 數字全同 |
| Notebook | 讀取已執行的 9 個程式格與全部輸出 | 16 格總計，0 error |

G 每位增加 15,771、D 6,132、C 65；四位改兩位合計減少 43,936，與正文及結果一致。小型線性 G 的分類梯度範數約 0.518739。四張圖的軸、矩陣、標籤與正文數值對得上。

本次互審實跑的是網路 forward、條件插值、解析梯度及數值案例；語音訓練與音訊評估屬於講義提供的後續操作流程。

## 修正驗收

- F0=0 改為「未檢出基頻的音框維持 0」，公式限定 `f0 > 0`。此寫法包含清音等未檢出基頻的片段。
- 純 AE 保存／載入段落補齊原 `save_model` 與 `load_model` 的 checkpoint 鍵名關係，轉換使用 `gen=False`。
- 參數圖 alt 修正語者數量文字。
- 題目 21 以明確數字指出 D、C 的參數量；選項排列已重新分配，答案內容保持一致。
- 程式區塊提供鍵盤聚焦，首圖 eager。

## 圖文、題目與連結

35 節的模型敘述、資料切分、前後處理、報告交付與 40 題題解均核對來源。64 個本地連結引用對應 30 個路徑，全數存在；23 張圖片的 width/height 均與檔案一致。圖中文字清楚，所引用的原片秒數對得上內容。使用專案內 assets/vendor/katex/katex.min.js，以 HTML entity 解碼後的文字解析 56 個公式，0 error；7 個程式區塊均有 tabindex=0。

## 主要來源

- [官方課程目錄](https://speech.ee.ntu.edu.tw/~hylee/dlhlp/2020-spring.php)
- [HW2 影片](https://www.youtube.com/watch?v=qn1Cs_iLbfw)
- [官方 HW2 slides](https://docs.google.com/presentation/d/1lKdhQaYQO4elmXrEoi3d8SDb1TzwMNcOBr9_oMXvPKA/edit)
- [BogiHsu Voice-Conversion](https://github.com/BogiHsu/Voice-Conversion)
- [hujinsen pytorch-StarGAN-VC](https://github.com/hujinsen/pytorch-StarGAN-VC)
- [StarGAN-VC 論文](https://arxiv.org/abs/1806.02169)
- [Disentangled VC 論文](https://arxiv.org/abs/1804.02812)
- [One-shot VC 論文](https://arxiv.org/abs/1904.05742)
- [LabelBinarizer 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelBinarizer.html)
