# 2017 Fall A1：從真實聲音到音素序列

配套已完成 8 組各 40 輪的訓練。解壓後可以直接重評模型、聽錄音、檢查每句的編輯距離，再重跑或修改設定。

## 開始

使用 Python 3.12，在這個目錄執行：

```bash
python -m pip install -r requirements.txt
python predict.py example_ark predictions.csv --checkpoint results/cnn-rnn-fbank/best.pt
```

開啟 `phoneme-follow-along.ipynb` 從第一格往下跑。17 個程式格會實際重算特徵、讀 ARK/LAB、驗算編輯距離與梯度、重評四份權重、走命令列 CSV 入口，再更新一個訓練 step。Notebook 原執行 17/17、零錯誤、六張圖；使用的環境版本在 requirements.txt。

`example_ark` 的 test 是全部 16 句實測 test 特徵，含 MFCC 與 FBank。train 則選三位講者各一句，共 847 格，供原格式讀取及切分練習。ARK 刻意採字串排序，LAB 倒序；`read_ark` 用完整 ID 配對，再按數字影格排序。

## 資料怎麼來

錄音與人工 PHN/TXT 來自 [NLTK 官方 TIMIT sample](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/timit.zip)。原檔 16 位講者、160 段錄音；每人都念過的 SA1/SA2 移除後留下 128 段，約 390.192 秒。完整來源授權文字放在 `data/TIMIT-LICENSE-README.txt`；原壓縮檔附在 `data/timit-nltk-sample.zip`。

|用途|講者|句數|影格|計分影格|
|---|---:|---:|---:|---:|
|Training|12|96|28,538|28,052|
|Development|2|16|5,022|4,975|
|Test|2|16|5,207|5,098|

Dev 是 dr2-faem0、dr6-mbma1，test 是 dr3-madc0、dr7-fblv0。全部句子、講者、來源檔名與 feature normalization 在 `data/data.json`。同一位講者的句子一起分配；每個 feature 的 mean/std 只由 training 算出。

每窗 25 ms，每步 10 ms，保留完整窗；16 kHz mono PCM、0.97 pre-emphasis、Hamming、512 點 FFT、23 mel filters。MFCC 取 13 維，lifter 22，第一係數用 log energy；FBank 使用 log filter energies。接上半徑 2 的 delta 與 delta-delta，分別成為 39/69 維。標籤取窗中心所在 PHN 區間，使用 Kaldi 60→48→39 表。

625 格 q 在 Kaldi 表沒有 48 類對應；madc0_si1367 錄音有 72,090 點、標註到 69,288，另有 17 格中心超出標註末端。這 642 格的 label 為 -100，在逐格 loss/accuracy 略過；完整輸入與解碼仍處理每一格。參考音素序列由有效標籤合併，預測序列使用全部預測。

重新從原 WAV 製作全部 features：

```bash
python prepare.py
```

程式會使用已附的 archive 解壓；若 archive 與 raw 都沒在目錄中，才從 NLTK 取得。下載包附帶的 features.npz 可直接用於訓練與評估。

## 四組實驗

四組均使用單層雙向 LSTM，每方向 64 hidden units、48 類輸出。CNN 分支另加 12 個 3×5 kernels、1×2 pooling、64 維投影。Adam 0.001、batch 8、clip 5、seed 20171005、40 epochs；每 epoch 12 steps，共 480 steps。

解碼順序為 48→39 → 五格 categorical mode → 合併相鄰重複 → 修剪兩端 silence → 字元表。平票優先保留中心；中心不在勝出集合時選窗內先出現者。類別代碼的大小不參與投票。

checkpoint 依 dev 平均編輯距離選，距離相同時比 dev cross-entropy；模型之間也用 dev 選出 CNN-RNN FBank。

|模型|參數|選中 epoch|Dev mean ED|Test raw mean ED|Test mode mean ED|
|---|---:|---:|---:|---:|---:|
|RNN MFCC|59,952|25|23.0625|32.1250|22.6250|
|CNN-RNN MFCC|87,600|29|21.1250|34.1250|24.1875|
|RNN FBank|75,312|33|21.0625|30.6875|22.2500|
|CNN-RNN FBank|99,120|34|19.5625|32.4375|21.6875|

最後一列同一份權重在 test 的總編輯距離由 519 降為 347。平均距離 347/16=21.6875；micro PER 347/602=57.6412%。39 類逐格正確數由 3270/5098 變為 3289/5098。所有四組都列出完整 test 逐句結果，選 checkpoint 與最終模型的依據是 development。

每個 results 子目錄有 best.pt、training.json、history.json、train/dev/test.json、逐句 CSV。最早直接 argmax 的四組訓練也保留在 `results/raw-selection`，用來理解為什麼原始序列距離可能偏好只有幾個音的早期模型。

## 重跑與修改

```bash
python train.py --architecture rnn --feature mfcc --output my-results/rnn-mfcc
python train.py --architecture cnn-rnn --feature mfcc --output my-results/cnn-rnn-mfcc
python train.py --architecture rnn --feature fbank --output my-results/rnn-fbank
python train.py --architecture cnn-rnn --feature fbank --output my-results/cnn-rnn-fbank
```

`--smoothing-window 1` 對照直接解碼，`--smoothing-window 3` 比較較窄投票窗；`--hidden 128` 增加記憶維度。結果放進新的 output 目錄，再看 dev 距離、錯誤 I/D/S 和訓練時間。

六張實算圖由 `python mechanisms.py` 產生，數值保存在 `results/mechanisms.json`。更動模型或資料後，先產生對應 train/dev/test 結果，再調整繪圖來源。

## 有原作業 ARK/LAB 時

```bash
python prepare_original.py YOUR_DATA --feature mfcc --output original-data
python train.py --data original-data --feature mfcc --output results/original-rnn
python predict.py YOUR_DATA original-predictions.csv --checkpoint results/original-rnn/best.pt
```

`YOUR_DATA` 裡的 mfcc/train.ark 與 label/train.lab 用來依 speaker 切出內部 train/dev/test，約 80%/10%/10%。至少三位講者才能分配三組。原本未標籤的 test.ark 留給 predict.py。

原課程提供的特徵可以直接讀取。公開樣本的 features 是此配套從 WAV 重算，提取參數列在上方。

## 原作業入口

Linux、macOS 或 Git Bash 可以使用：

```bash
sh hw1_rnn.sh example_ark rnn.csv
sh hw1_cnn.sh example_ark cnn.csv
sh hw1_best.sh example_ark best.csv
```

三者分別載入 RNN MFCC、CNN-RNN MFCC、CNN-RNN FBank。run_rnn.sh/run_cnn.sh 保留原 A1 HTML 的命名。Windows PowerShell 直接使用同等的 `python predict.py` 命令。

CSV 第一列 id,phone_sequence；每句一列，id 去掉最後的影格編號。48phone_char.map 的字元按音素名稱查表，內部 silence 保留。

## 來源

- [2017 A1 原頁](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A1.html)
- [官方 52 頁投影片](https://docs.google.com/presentation/d/1k5-gTusho2SQdtcB2p3fiBwNiYVqou00p1QOi9uO_-4/edit)
- [Kaldi TIMIT map](https://github.com/kaldi-asr/kaldi/blob/master/egs/timit/s5/conf/phones.60-48-39.map)
- [python_speech_features](https://github.com/jameslyons/python_speech_features)
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- 原 2017 作業兩張 map 的公開保存：[48→39](https://raw.githubusercontent.com/k123321141/ADLxMLDS2017/HEAD/hw1/data/phones/48_39.map)、[char map](https://raw.githubusercontent.com/k123321141/ADLxMLDS2017/HEAD/hw1/data/48phone_char.map)

本次實測使用 PyTorch 2.15 CPU；原投影片列的是 2017 年套件環境與競賽期限。原 PDF/PPTX 已附在 sources/，可逐頁對照當年的規格。
