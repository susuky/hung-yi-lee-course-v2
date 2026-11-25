# Single Neuron：從機率、信件分類到 XOR

先打開 `notebooks/20261121-singleneuron2015.ipynb`。裡面保留已執行的表格、12 張計算圖，以及原投影片第 8、13、30、32、33 頁；直接往下讀，就能從兩個機率算到完整的 2→2→1 網路。

## 安裝與開啟

在解壓縮後的最外層目錄執行：

```bash
python -m pip install -r assets/labs/singleneuron2015/requirements.txt
python -m notebook notebooks/20261121-singleneuron2015.ipynb
```

只想從頭執行並保存結果，可用：

```bash
python assets/labs/singleneuron2015/run_notebook.py
```

這個入口使用啟動它的同一個 Python。另存執行後的 Notebook：

```bash
python assets/labs/singleneuron2015/run_notebook.py --output notebooks/my-single-neuron.ipynb
```

## 先改哪裡？

Notebook 開頭的 `CFG` 集中放置設定。改完後由上往下重新執行，表格與圖會一起更新。

| 想觀察的問題 | 設定 |
|---|---|
| 兩個機率的外插 | `fit_x`、`fit_p`；兩個 x 不同，兩個機率在 0 與 1 之間 |
| 一封信的哪些特徵推高分數 | `email_x`、`email_weights`、`email_bias` |
| 分類線如何移動 | `thresholds`，機率門檻在 0 與 1 之間 |
| 多個類別的輸出 | `multiclass_logits` |
| XOR 的隱藏座標 | `hidden_weights`、`hidden_bias` |
| XOR 的分界與輸出機率 | `output_threshold`、`output_gain`；本篇推導使用正的增益 |
| 兩組信件的訓練 | `counts`、`spam_counts`、`gd_steps`、`gd_rate`、`gd_initial` |
| loss 與曲率 | `loss_label`、`loss_scores` |

兩組訓練資料使用 `fit_x` 的兩個位置。每組 `counts` 是總封數，`spam_counts` 是其中的 spam 封數；本篇有有限閉式解的例子，兩組都同時含 spam 與非 spam。改變資料比例時，可一起修改 `fit_p`，讓外插與訓練描述同一組比例。

先試三個改動：

1. 把 `fit_p` 換成 `[0.2, 0.6]`，並把兩組 spam 數換成 `[2, 6]`。odds 的倍率仍是 6，bias 則會改變。
2. 保持隱藏層，依序把 `output_threshold` 改成 0.5、0.65、0.8。把四個隱藏輸出總和與門檻放在一起看。
3. 把 `gd_steps` 改成 20，對照每一步的兩組預測、梯度和參數。預設起點的 weight 先變負，之後才轉向正值。

原稿中的數字與本文的預設算例寫在各節說明；修改設定後的實際結果，以重新執行的表格與圖為準。

## 每次執行留下什麼？

Notebook 會寫到 `assets/labs/singleneuron2015/runs/notebook/`：

- `config.json`：這次使用的設定。
- `results.json`：12 組計算結果，以及全部梯度下降步驟。
- `two-point-fit.csv`：機率直線、logit 與 sigmoid 外插。
- `xor-corners.csv`：四個角落的隱藏輸出、總和與最終機率。
- 12 張 PNG：外插、logit、信件貢獻、分類線、多類輸出、隱藏座標、XOR／XNOR、loss、曲率、訓練與背景線索。

也可以直接執行算例程式：

```bash
python assets/labs/singleneuron2015/singleneuron_examples.py --output assets/labs/singleneuron2015/runs/my-run
```

使用保存的設定：

```bash
python assets/labs/singleneuron2015/singleneuron_examples.py --config assets/labs/singleneuron2015/runs/notebook/config.json --output assets/labs/singleneuron2015/runs/from-config
```

## 對照原稿時，看這幾個位置

第 8 頁明列 p(0)=0.1、p(1)=0.4；本篇用這兩點求出一組新的 logit 直線。第 13 頁另給 x=3 時的分數 z=1.5，Notebook 分開計算。

第 30 頁左邊的表是 XOR，右邊的邏輯接線是 XNOR。第 32 頁顯示隱藏輸出的四捨五入數字，本篇選定一組明確權重來重現它們。第 33 頁兩個紅點的座標文字互換，Notebook 逐項重算並標到對應位置。

預設規則是 p≥0.5 判 yes。把兩類隱藏輸出總和記為 s_no 與 s_yes（約 0.5378828427、0.7784844518），XOR 的有效門檻為 s_no<t≤s_yes；若要把分數變號後也得到互補的 XNOR 分類，取 s_no<t<s_yes。預設 0.65 落在其中。

原稿第 29 頁備註中的坦克與天氣故事，另以四種明列組合做成自訂小例子。它的資料與正確率都在 Notebook 逐列展示。

完整講義、37 頁原稿與指定閱讀一併保留在解壓縮目錄。沿講義中的來源連結，可直接回到對應頁。
