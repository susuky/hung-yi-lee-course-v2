# 2015 秋季課程導讀與機器學習入門

兩本 Notebook 各附預設版與自訂版，共四份已執行檔。數學本重算 24 組例題；訓練本讀取十二組保存實驗，再用本輪參數訓練四個新模型。表格、CSV、圖和模型都從當次輸出目錄讀取。

## 開始執行

在解壓目錄開啟 PowerShell，安裝依賴：

```powershell
python -m pip install -r assets/labs/mlintro_fall_2015/requirements.txt
```

用 Jupyter 開啟下列 Notebook，修改參數格後執行 Run All。也可直接使用 runner；四行命令各自執行一份：

```powershell
python assets/labs/mlintro_fall_2015/run_notebook.py --input notebooks/20261122-mlintro-fall-2015-math.ipynb --timeout 600
python assets/labs/mlintro_fall_2015/run_notebook.py --input notebooks/20261122-mlintro-fall-2015-math-custom.ipynb --timeout 600
python assets/labs/mlintro_fall_2015/run_notebook.py --input notebooks/20261122-mlintro-fall-2015-training.ipynb --timeout 600
python assets/labs/mlintro_fall_2015/run_notebook.py --input notebooks/20261122-mlintro-fall-2015-training-custom.ipynb --timeout 600
```

runner 預設把執行輸出存回該 Notebook；可加 `--output notebooks/my-run.ipynb` 另存。從別的工作目錄啟動時，給 runner 完整路徑即可；相對輸入會從課程根目錄解析。

| Notebook | 內容 | 輸出目錄 |
|---|---|---|
| math | 24 組固定算例，包含完整輸入、所有中間值與 16 圖 | runs/math-default |
| math-custom | 修改輸入與設定後，重算同一組公式 | runs/math-custom |
| training | 十二組保存實驗，加四個 seed 53 新模型、10 圖 | runs/training-default |
| training-custom | 改資料、架構、Adam 與批次設定，加四個 seed 31 新模型 | runs/training-custom |

表中的路徑皆以本目錄為起點。要保留不同實驗，在數學本修改 `RUN_NAME`，訓練本修改 `OUTPUT_NAME`；同名輸出會更新。

## 數學本的參數與輸出

`data.json` 列出全部原始輸入，`intro_examples.py` 實作 24 組計算。Notebook 的 `CHANGES` 會套用到一份新輸入後重算；預設保存的 `results.json` 可供對照。每群的原始輸入、候選、梯度與輸出皆可從本輪 JSON 和 CSV 追查。

例題依序包含函數選擇、單一神經元、九參數網路、線性串接、硬／軟視覺編碼、LLC、空間 pooling、原典結果、深淺參數量、同位檢查、sigmoid 逼近、有限點插值、三角形函數、菱形標籤、逐層梯度、排序、序列、摘要、偵測與姿態推論。

## 十二組保存的菱形實驗

標籤由講義明列的 16 個菱形距離決定。訓練資料 seed 為 20261122，2,000、5,000、10,000 筆使用同一組輸入的巢狀前綴；驗證 2,000 筆、測試 10,000 筆，分別使用 seed+1、seed+2。測試正類 5,039 筆，固定猜 1 的正確率是 50.39%。

淺層為 2→125→1，共 501 個參數；深層為 2→14→14→14→1，共 477 個參數。兩者使用 tanh 隱藏層、線性 logit、平均 binary cross-entropy 與 float64。初始化 seed 17／29 各訓練一次；100 epochs、batch 256、learning rate .01，Adam β1=.9、β2=.999、ε=1e−8。ε 加在平方根外，最後不足一批時以實際筆數平均。

相同 100 epochs 下，三個樣本量分別更新 800、2,000、4,000 次。每個架構與樣本量先依驗證 BCE 選 epoch，再選 seed；相同值保留較早項目。測試集讀取該模型的保留結果。

| 架構 | 筆數 | 選定 seed | epoch | 測試答對／10,000 |
|---|---:|---:|---:|---:|
| 淺層 125 | 2,000 | 29 | 2 | 4,954 |
| 淺層 125 | 5,000 | 29 | 5 | 5,063 |
| 淺層 125 | 10,000 | 17 | 87 | 4,967 |
| 深層 14×3 | 2,000 | 17 | 100 | 6,408 |
| 深層 14×3 | 5,000 | 17 | 99 | 5,545 |
| 深層 14×3 | 10,000 | 29 | 95 | 6,837 |

訓練本的 `INSPECT_RUN` 可選一組保存模型，逐項展示首批輸入、全部參數梯度、Adam m/v、偏差校正、實際更新及前後權重。每輪曲線、選模表、預測與決策區域均保留。

## 修改訓練設定

訓練本的 `CONFIG` 控制新實驗，`OUTPUT_NAME` 決定輸出目錄。預設新實驗用 data seed 53、1,000／2,000 筆、60 epochs、batch 256，兩個架構各訓練兩個樣本量。自訂版改成 data seed 913、800／1,600 筆、80 epochs、batch 128、learning rate .008、β1=.85、β2=.995、ε=1e−7，並用 2→80→1 與 2→10→10→10→1，初始化 seed 31。

每次 Run All 會重新產生本輪資料、訓練新模型、依本輪驗證 BCE 選模型，接著匯出全部表格與圖。若增加 epochs、樣本量或隱藏層寬度，執行時間會隨之增加。

## 檔案怎麼讀

| 路徑 | 內容 |
|---|---|
| data.json / results.json | 24 組原始輸入及預設計算結果 |
| training/config.json / training/results.json | 十二組保存實驗的設定、切分、模型與選模結果 |
| training/*-data.npz | 輸入 X、標籤 y、距離 margin 與原 ID |
| 每個模型的 updates.npz | 全部參數狀態、每次梯度、批次 loss、梯度 norm 與每輪樣本順序 |
| 每個模型的 first-update.npz | 首批完整前傳、反傳與 Adam 更新 |
| 每個模型的 checkpoints.npz / history.json | 每輪狀態、初始／最後／最佳模型和成本曲線 |
| 每個模型的 *-predictions.npz | 各切分輸入對應的 logit、機率及預測 |
| runs/math-*/results.json | 本輪 24 組算例的輸入與計算結果 |
| runs/training-*/notebook-results.json | 本輪設定、保存與新實驗結果、CSV 與圖清單 |
| runs/*/new-training/ | 該輪新資料、模型、全部更新與預測 |
| runs/*/csv/ | 全輸入、中間值、選模與預測表，可逐欄計算 |
| figures/math/、figures/training/ | 講義採用的 16 張數學圖與 10 張訓練圖 |

完整離線包為 `mlintro-fall-2015-full-lab.zip`，包含兩篇講義、四份 Notebook、原稿與閱讀材料、錄影、算例、資料和模型。來源頁碼與錄影時間可從講義末尾索引返回。
