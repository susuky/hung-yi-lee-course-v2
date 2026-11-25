# 104-1 HW1：從一個 frame 到 predict.csv

這個實驗包接著原作業的 ARK、LAB、MAP 格式，一路算到 forward、backward、momentum、選模與提交檔。先開 Notebook，改設定後按 Run All，就能看到這次執行的完整數表和16張圖。

## 開始

在解壓根目錄執行：

    python -m pip install -r assets/labs/mlds2015_fall_hw1/requirements.txt
    python assets/labs/mlds2015_fall_hw1/run_notebook.py --input notebooks/20261122-mlds2015-fall-hw1.ipynb
    python assets/labs/mlds2015_fall_hw1/run_notebook.py --input notebooks/20261122-mlds2015-fall-hw1-custom.ipynb

Runner 會完整執行選定的 Notebook，再將實際輸出寫回該檔。要保留原 Notebook，可另外指定：

    python assets/labs/mlds2015_fall_hw1/run_notebook.py --input notebooks/20261122-mlds2015-fall-hw1.ipynb --output notebooks/hw1-my-execution.ipynb

從其他工作目錄呼叫時，使用 runner 的完整路徑。未指定 --workdir 時，它會自動以解壓根目錄執行；--input 的相對路徑可依解壓根目錄解析。執行後的 CSV 下載連結以 notebooks 目錄為基準，因此新 Notebook 請仍存放在該目錄。

如果只想從終端機重算：

    python assets/labs/mlds2015_fall_hw1/run_lab.py --out runs/mlds2015-fall-hw1/manual
    python assets/labs/mlds2015_fall_hw1/run_lab.py --data assets/labs/mlds2015_fall_hw1/data.json --out runs/mlds2015-fall-hw1/manual-fixed --fixed-only

第一條會重算20組並訓練小網路；第二條只重算固定算例。終端機入口產生 JSON／模型／CSV，Notebook 另外產生完整展示表格與圖片。

## 改設定後看哪裡

Notebook 的 DATA 是原輸入的獨立副本；改 DATA 後，換一個 RUN_NAME 就會寫到新的 runs/mlds2015-fall-hw1/<RUN_NAME>。

- network：兩筆輸入、gold、完整15參數與 learning rate。
- geometry／context：window、shift與拼接半徑；同句端點採重複首末frame。
- momentum：learning rate、momentum、L2、每批衰減與初始velocity。
- stable／dropout：logits、gold、drop probability與指定mask。
- toy_training：seed、hidden、context radius、epoch、batch、learning rate／衰減、momentum、L2、初始化variance。
- toy_dataset：每個split的ID、完整座標與train/validation labels。

hidden 可以是一個整數，或像 [3,2] 的多層列表。當次所有圖與後續表格都讀同一個 RUN_DIR。

| 版本 | 輸入→hidden→輸出 | 更新次數 | epoch狀態 | 選中epoch | validation CE |
|---|---|---:|---:|---:|---:|
| default | 2→4→3 | 160 | 81 | 80 | 0.04097183447682118 |
| custom | 6→3→2→3 | 96 | 33 | 32 | 0.9154464030133673 |

Custom 同時改 seed、context、層數、batch與優化器設定，展示各個設定確實會進到實際運算。要研究單一設定的影響，固定其他欄位，再另存一個 RUN_NAME。

## 這次使用的資料

原作業 PDF 是 [MLDS_HW1_104_1](../../../sources/pdf/mlds2015-fall-hw1-104-1.pdf)，共71頁。maps 內保留原48→39與1943-state對照。

實際可重跑的訓練資料是 data.json 明列的8筆train、4筆validation、4筆test，每筆原始特徵為2維，類別為 aa／ao／ae。Test未附gold；預測輸出為4列phone39。原作業的69維Fbank、39維MFCC、1943-state與兩個baseline設定，分別在固定算例與原表中完整呈現。

前處理只由train求population mean/std；常數欄scale設1。Context依同一句的整數frame序號取鄰幀；原ARK列序保留。Validation依其CE選模型，嚴格較小才換best，同分留較早。類別argmax精確同分時取classes列表第一個。

## 保存了什麼

每次 Notebook Run All 會生成：

| 路徑（相對RUN_DIR） | 內容 |
|---|---|
| fixed/data.json | 當次全部固定例輸入 |
| fixed/results.json | 20組的全部輸入、中間量與結果 |
| toy-data/ | 當次train/valid/test ARK與可用LAB |
| training/results.json | 全資料、初值、逐次gradient/velocity/參數、每輪狀態與選中模型全部預測 |
| training/history.csv | 每輪loss、accuracy與選模紀錄 |
| training/selected-model.npz | 選中權重、bias與train-only mean/scale |
| training/predict.csv | Id,Prediction標頭與四筆phone39 |
| csv/ | 逐組全部scalar座標與逐表CSV |
| figures/ | 當次16張圖及manifest.json |

Default有397份CSV，custom有420份。多層hidden會增加逐層表格，所以兩版檔數不同。巢狀欄位用完整JSON列表保存；各組 all-values.csv 另外把每個scalar依path展開。Notebook中超過24列的表可展開，包含完整1943-row MAP、全部160／96次更新與81／33個epoch狀態。

Lab根目錄的 results.json／training/ 是正式預設的保存結果。Notebook重跑產物放在 RUN_DIR。

## 運算慣例

每筆資料為row，W[input,output]。隱藏層採sigmoid；分類輸出採softmax與batch mean cross-entropy。Half-MSE算例另明定逐座標sigmoid輸出，其導數完整另外展開。

正則項為 λ/2 乘全部weights的平方和，bias不加入。Momentum採：

    v_new = mu * v_old - eta * gradient
    theta_new = theta_old + v_new

每批更新完成後，下一批的eta乘 learning_rate_decay。最後不足整批仍做一次更新。更新前先算齊全部梯度，再同時寫回所有參數。

Gaussian初始化欄位是variance；取樣使用std=sqrt(variance)。Dropout算例明定drop probability，保留值除以keep probability。原real baseline只印Dropout .1，講義保留該原欄位及其未標keep/drop的來源狀態。

## 跟著原題寫報告

原題要求A4、字級12、最多4頁；報告內部分為資訊/分工10%、方法與bug40%、實驗50%。可以依序寫：

1. 每個split的資料量、utterance切分、前處理與MAP。
2. 完整架構與超參數，包含bias、初始化尺度、batch、momentum、衰減單位與dropout定義。
3. 固定split的比較表：train/validation loss與正確率、選中epoch、執行時間。
4. 選模理由、實際觀察到的錯誤、提交檔欄位與改進方向。

原p50的Accuracy60／Report40／Implementation20並列，講義照原頁保留；原p48–49的10／40／50是report內部比例。逾時範例採「小時向上取整，再按24小時半衰期」的指數解讀。

2015年原題允許矩陣運算／GPU加速套件，要求自行實作神經網路與反向傳播。這份實驗的模型運算使用NumPy；Notebook展示使用pandas與Matplotlib。
