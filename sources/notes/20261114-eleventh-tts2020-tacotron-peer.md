# Tacotron 2020 圖文與數值互審

結果：通過。44 節正文、44 題與解說、34 格 Notebook（16 個已執行程式格）全文已讀。

## 來源與圖文

完整核讀原片的 103 段 medium ASR、官方 52 頁 PDF、52 張 PPTX 與 25 頁有效講者備註。Tacotron 2017 與 Tacotron 2 兩篇共 10 頁全文及原尺寸頁面全部核讀。32 張採用原幀、8 張實驗圖逐張看過；三張修訂圖再次以原尺寸查看。原圖中的音素、duration、F0、encoder、attention、decoder、stop、postnet、MOS 與台語示範均與旁文相符。

論文設定分清 2017 架構圖的 r=3、attention ablation 的 r=5、MOS 實驗的 r=2，以及 Tacotron 2 的 r=1。2017 使用補零尾端訓練；Tacotron 2 使用獨立 stop token。WaveNet 訓練所用 predicted features 在 teacher forcing 下保持與真實波形對齊。

## 獨立數值重算

1028 項比較、216308 個數值全部通過。獨立 NumPy 重建卷積、雙向 GRU、location attention、decoder 與 postnet，逐一對照保存權重及三種推論設定的全部 64 個測試字串。Torch 僅讀取權重並重現指定的 dropout 亂數遮罩，未匯入作者網路實作。

全部 828 個有效測試框的對齊與 64 筆 stop 長度相符。保留固定真實跨度與 stop 後重新計算 postnet 的兩種邊界：free-running＋dropout 的 MSE 分別為 0.00012078935833415017 與 0.0001673063951947137。正文如實呈現後者比 raw MSE 稍大，並將改善建議對準訓練與單句推論的尾端鄰域。

另獨立重建 368 筆合成資料、dropout 非線性平均、teacher-forcing/free-running 梯度、CBHG 全部 28 個輸入的有限差分與線性特徵分布例子。完整結果見同前綴 peer-numerics.json。

## 已修正的閱讀問題

- 講者姓名改為李宏毅。
- 五處論文來源連結依目前保存的 PDF 修正章節與頁碼，包括 2017 §3.3、§4、§5、§5.2，以及 2018 §3.1、§3.2、§3.3.1–3.3.2。
- 特徵圖加共用能量色階與頻帶標籤；attention 圖加共用 0–1 色階；深棕色格的數值改白字。Notebook 中的對應圖已同步。
- 四段音訊補上與圖說一致的可辨識名稱，作者 helper 同步更新。

24 條 KaTeX、52 個本機引用、40 張圖片尺寸、11 張可鍵盤操作的表格、1 個程式區與 4 個音訊控制均通過。Notebook 16 個程式格都有執行次數，無 error 輸出。

整合時接續檢查桌面與手機頁面，以及四段音訊實際播放。
