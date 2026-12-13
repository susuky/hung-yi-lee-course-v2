# 半監督多說話者 TTS：講義與六組實作

解壓縮後開啟 index.html，即可讀完整講義、做32題練習、放大原圖、看五頁論文及播放原片與70段作者示範音訊。圖片按「原尺寸」可逐字看細節，按 Esc 回到原段落。寬表格可以滑動，鍵盤 Tab 聚焦後可用方向鍵。

## Notebook

notebooks/semi-supervised-multispeaker-tts-2020.ipynb 是預設版，另一份 -custom 是自訂版。兩本各14個程式儲存格，六組全部輸入、中間值、梯度、參數更新及四張圖均已執行。

在已安裝 Python 的環境安裝 numpy、matplotlib、jupyter、nbformat、nbclient、ipykernel，從解壓縮根目錄啟動 Jupyter，開啟 notebooks 內檔案。修改 CONFIG 後執行全部儲存格即可。這些小型計算使用 CPU，不需語音語料或 GPU。

## 六組實作

- T01：L2／平方L2距離、softmax、交叉熵、全部H與E更新。
- T02：CTC完整81條路徑、forward–backward、條件posterior與梯度。
- T03：原碼分段條件、blank、段平均、straight-through梯度。
- T04：speaker affine、聲學讀出與全部參數梯度；M保留為固定輸入。
- T05：三loss、四條訓練支路的每次更新，以及頻譜差分loss。
- T06：14列原研究數值、MOS/CER差、編輯距離、SNR與標註預算。

assets/labs/semi_tts_2020/equations.md 列出全部計算約定。data/inputs-default.json、inputs-custom.json 是參數；results 與 notebook-results 檔保留完整浮點數值。Python計算與顯示程式都在同一個資料夾。

## 原始資料

sources/video 保留原片；assets/frames 保留34張候選幀與312秒補充幀；sources/papers保留正式ISCA PDF。作者程式在sources/code，五句14方法音檔在assets/audio/semi_tts_2020。assets/readers內的來源頁把所有素材連回講義。

影片全監督MOS為3.55±0.038，正式論文為3.59±0.066，講義各自保留。論文Eq.2用L2，原碼採平方L2；T01同時計算兩版，其餘小型算例採標明的原碼規則。
