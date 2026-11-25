# RNN、LSTM與BPTT：2015原課完整實驗包

先開啟根目錄的 index.html，兩篇講義、80題選擇題與24題手算詳解都可離線閱讀。圖說的時間可直接跳到保存的完整影片。

## 兩篇內容

- rnn-memory-2015：144+177進位、RNN三步狀態、九步／五步LSTM讀寫、有限sigmoid、語言模型、CTC／R-CRF、原音樂與文字展示，以及16維RNN與LSTM完整實訓。
- bptt-gradients-2015：18參數RNN與16參數LSTM逐步反傳、共用梯度與一次更新、sum/mean、截斷邊界、雙向對齊、50步陡壁、clipping、Jacobian、cell直通路徑與Pascanu原典。

原課為2015/05/01與05/08，錄影長度59:00.544、39:13.792；原稿44頁與22頁、20與12份非空講者備註。講義中的新增算例與完整訓練各自標出條件，23組固定算例保存於results.json。

## 開啟Notebook

在解壓後的根目錄執行：

    python -m pip install -r requirements.txt
    python run_notebooks.py both

也可在Jupyter／VS Code開啟notebooks資料夾的兩個.ipynb。Notebook已保存執行結果；命令會把這次執行輸出寫到assets/labs/rnnmemory2015/notebook-output。

若在原課程專案內執行：

    python assets/labs/rnnmemory2015/run_notebooks.py rnn
    python assets/labs/rnnmemory2015/run_notebooks.py bptt

兩份Notebook的setup以TRAINING_DIR指定要讀取的訓練run；資料、batch、選模結果、第一步參數與曲線隨它一起切換。也可用run_notebooks.py both --training-dir runs/length18-seed18。RNN Notebook可改SPLIT、SAMPLE、UNIT與一串讀寫commands；BPTT Notebook可改ETA、LOSS_WEIGHTS、FORGET_BIAS。完整數值表可展開並橫向捲動，保存全部列與向量。輸出包含完整forward/backward表、一次更新、指定sample的全部hidden／cell／gates與最後輸出對input的梯度。

## 完整訓練資料

training/data.npz保存train2048、validation256、test512條9步序列，long256條36步序列，以及每種128條的delay2/4/9/18/36/72。隨機讀寫value均勻取[-.5,.5]；command的[-1,0,1]機率為[.1,.55,.35]；read機率.4，最後一步強制讀取。純延遲只在第1步寫入、最後一步讀取，中間value仍有隨機干擾。

兩模型使用相同資料與2000組batch索引，16 hidden、float64、Adam lr=.003、global norm clipping=1。data/model/batch seeds分別20261121、17、29。RNN337個參數，LSTM1297個；固定零初態。每50步用9步validation MSE選模，這次兩者best_step都是2000。

training/rnn與training/lstm各包含：

- initial.pt、step1.pt、best.pt、last.pt：模型與Adam狀態。
- first_update.npz／json：第一批64×9預測、目標、所有參數舊值、raw／clipped梯度、Adam m/v與新值。
- training_trace.npz與history.json：全部2000次batch loss／raw norm，以及41次validation。
- predictions.npz與results.json：initial／best／last的所有10種split。
- diagnostics.npz／json：test、long、delay9/36/72前8筆的逐步狀態與最後輸出對input的梯度。
- readout.json、selected-delay72-trace.json：選定delay72 trace的可讀紀錄，位於training根目錄。

tables包含23組算例的逐項值、完整第一步參數表、2000次更新、validation與逐步states；figures包含8張訓練與延遲分析圖。

9步test RMSE：RNN .06116138、LSTM .02193319。72步純延遲最後一步RMSE：RNN .31029623、LSTM .80165991。36步隨機讀寫的read=0 RMSE則是RNN .05111437、LSTM .06611771。原始checkpoint與曲線保留這些結果。

## 改設定重跑完整訓練

example-config.json示範將train_length改為18、model_seed改為18，其餘主要設定維持原例。用新輸出目錄執行：

    python assets/labs/rnnmemory2015/memory_train.py prepare --out runs/length18-seed18 --config assets/labs/rnnmemory2015/example-config.json
    python assets/labs/rnnmemory2015/memory_train.py train --kind rnn --out runs/length18-seed18
    python assets/labs/rnnmemory2015/memory_train.py train --kind lstm --out runs/length18-seed18
    python assets/labs/rnnmemory2015/memory_train.py diagnostics --out runs/length18-seed18

prepare使用config中的資料條數、長度、步數與seeds生成資料及batch索引；train讀取同一run的config與資料。要從Notebook重新訓練，將最後一格RUN_FULL_TRAINING改為True。每次完整2000步的程式在memory_train.py，Notebook也直接顯示訓練迴圈。

## 實際執行環境與核對

製作環境：Python3.12.14、NumPy2.5.4、PyTorch2.15.0+cpu、pandas3.1.1、matplotlib3.11.2、nbformat5.11.1、nbclient0.11.0。requirements列出執行所需套件；各數值以float64計算。

23組固定算例由獨立實作比較5697項，79個參數採五點有限差分，最大scaled error約4.43e-12。完整訓練另以NumPy與PyTorch標準RNNCell／LSTMCell獨立重建，711644項比對最大誤差8.44e-15。報告位於reports，原實驗程式與作者處理腳本一併保存。

## 來源

官方課表：https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLSD15.html

原片、PDF／PPTX、全部STT回應、原典、音樂MIDI與採用的原尺寸圖均保存在sources與assets。文字與音樂展示的線上入口保留在講義內。來源對照為sources/notes/20261121-rnnmemory2015-full-coverage.json，逐段時間索引也附在各篇末尾。
