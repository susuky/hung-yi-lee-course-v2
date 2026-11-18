# 可解釋性講義閱讀與圖像紀錄

更新：2026-11-10
講義：content/lessons/interpretability.json
狀態：ready；正文 18 節、25 張原片幀、10 題練習。

## 官方原來源

- WQY85vaQfTI：2021 中文上集，49:08。creator zh-TW 字幕 1367 段，00:00.80–49:07.73 全讀；按 1–300、301–600、601–900、901–1200、1201–1367 段順序讀完。
- 0ayIPqbdHYQ：2021 中文下集，22:45。creator zh-TW 字幕 558 段，00:01.14–22:44.26 全讀；按 1–300、301–558 段順序讀完，包含最後問答。
- ml2021-xai-v4：官方 xai_v4.pdf，42 頁全讀；先讀 1–30，再讀 31–42。檔案 sources/pdf/ml2021-xai-v4.pdf、sources/text/ml2021-xai-v4.json。
- 字幕與影片取得記錄：sources/notes/author-interpretability-acquisition.json。
- PDF 取得記錄：sources/notes/author-interpretability-materials.json。
- 進度分片：sources/production/author-interpretability.json。

## 來源內容對應

上集：可解釋性動機與人能閱讀的規則、局部與全域問題、修改輸入的實驗、遮擋圖顏色、損失梯度、角色分類的背景捷徑、馬匹浮水印、SmoothGrad、梯度飽和、表示降維、attention、BERT 詞性/NER probe、語音辨識表示的 TTS 重建與男女聲/鋼琴背景兩組示範，均已閱讀並重組於正文。

下集：filter activation maximization、類別分數最大化、像素正則化、generator 限制、LIME 以及最後「新增非數字類別」問答，均已閱讀。最後問答在來源中屬尚未執行的提案；正文保留這個事實，說明如何準備資料與設計實驗。

## 原片圖

720p 影片：sources/video/WQY85vaQfTI.mp4、sources/video/0ayIPqbdHYQ.mp4。
共抽取 36 張（上集 23、下集 13），正文選用 25 張（上集 17、下集 8）。
所有抽取圖已看過 contact sheet；1088、1345 是補抽的完整展開圖並另外看過全尺寸。
另單獨全尺寸核對上集 1749、1764、2372，下集 672、740。
上集 1298 的第三張遮擋圖尚未出現，改用 1345；1058 的全域問題尚未展開，改用 1088。
672 的原公式是負像素絕對值總和，正文完整保留絕對值，再於像素介於 0–1 的例子下化簡。
740 原圖是紅鶴、鵜鶘、甲蟲等類別，正文按實際圖面寫圖說。
原片聲音示範另保留 45:48、47:37 的必要播放連結。

正文使用的每張圖列於 production.frames；每個 figure 都有可辨認圖說、原片時間與影片連結。

## 補充論文的實際閱讀範圍

- Axiomatic Attribution for Deep Networks（1703.01365）：第 2–3 節；Sensitivity、Implementation Invariance、IG 定義與 completeness。第 4 節只讀開頭，未列全篇完成。
- SmoothGrad（1706.03825）：第 2 節含 2.1、2.2 完整讀完；使用其輸入加噪後平均梯度的基本定義。
- LIME（1602.04938）：第 3.1–3.4 節完整讀完，含可讀表示、鄰近抽樣與加權擬合。
- Designing and Interpreting Probes with Control Tasks：ACL 官方頁摘要；正文只補控制任務與 selectivity 的基本想法。
- Sanity Checks for Saliency Maps：摘要及 NeurIPS 論文第 2 頁的方法說明；核對參數隨機化與標籤隨機化。未列全文完成。
- Attention 的兩篇論文、語音重建與圖像視覺化論文：由官方課程引用與解說理解，沒有另將其論文全文列為已讀。

## 例子與人工覆核

講義另設遮擋分數、二維線性梯度、SmoothGrad 次序、IG 平台函數、IG 乘法函數與兩基準、attention 加權項、XOR probe、像素正則化與 LIME 二區域例子。均在正文交代數學設定，未寫成來源實驗結果。

progress_ui 已全文校閱 18 節與 10 題：IG (3,3)/(6,0)、SmoothGrad (1,1)、attention、XOR、LIME 殘差與其他手算一致。採納讀感調整，把「數值由實際重跑取得」改為「重跑時記錄各組數值」。資料實驗是供讀者重做的設計。

資料格式、原圖路徑、內部連結與數值驗證已執行；修正相關講義 ID 為 regularization-dropout。手機畫面由根任務整合驗收。
