# Deep RL（2017 秋・1）完整實驗包

先開 `notebooks/fall2017-rl1.ipynb`。它已保存全部輸出，也可由上到下重新執行。

解壓後保留 `experiments/`、`notebooks/`、`sources/` 的目錄關係。Notebook 可在根目錄或 notebooks 目錄啟動。

## 安裝與啟動

本次實際環境：Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu，float64。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate
python -m pip install numpy matplotlib torch jupyterlab nbformat nbclient
python -m jupyter lab notebooks/fall2017-rl1.ipynb
```

Notebook預設重新計算8組公式、載入3份checkpoint、解出500份policy的精確期望、重算24條保存軌跡，再重播迷宮4,000筆共同觀察。Q-learning用4,000次backup；Dyna另加20,000次planning，因此兩法合計28,000次。七張實驗圖和完整MUSE補算也都在裡面。

## 從命令列重跑

在解壓根目錄執行：

```bash
python experiments/fall2017_rl1_numeric.py
python experiments/fall2017_rl1_training.py
python experiments/fall2017_rl1_walkthrough.py
```

第一支產生固定小算例與四張圖。第二支重新訓練58參數策略500次、每批64局，保存第0/100/500次checkpoint，並重做Q-learning／Dyna迷宮比較和三張圖。第三支計算原論文完整SGNS policy reward與更新U/V之後的value target。重跑會寫入本包的 `experiments/output/fall2017-rl1/`；比較不同設定時，將另一組放在另一個解壓資料夾即可。

## 檔案

- `numeric-results.json`：八組完整矩陣、公式結果、梯度與finite difference。
- `supplemental-results.json`：完整SGNS、正例簡化獎勵、交替value target各自列值。
- `training-config.json`：亂數種子、網路、步數、optimizer與迷宮設定。
- `policy-training-results.json`：全部500次評估、baseline前後、24條完整軌跡。
- `policy-checkpoint-0000/0100/0500.json/.pt`：參數、policy、精確值與PyTorch模型。
- `maze-recorded-data.npz`：共同觀察與每次實際抽到的planning pairs。
- `maze-training-results.json`：兩張Q表、評估歷史與greedy路徑。
- `sources/notes/20261121-fall2017-deeprl1-full-reading.md`：原始來源、實讀頁碼、兩片全文區間、口述與問答對照。
- `sources/pdf/`、`sources/papers/`：Notebook連到的官方投影片和四份原文。

學生圖與迷宮沿官方投影片；其餘小矩陣和訓練設定是講義實驗。原課MUSE與論文結果，請沿閱讀檔的頁碼回到對應來源。
