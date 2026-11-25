# 反偽造防禦：把PGD、濾波和訓練一起跑

開啟 `notebooks/adversarial-spoofing-defense-2020.ipynb`，依序執行全部儲存格。改參數版是同目錄的 `adversarial-spoofing-defense-2020-custom.ipynb`。需要 Python、NumPy、Matplotlib、IPython 與 Jupyter。

兩本都列出六題的全部輸入、逐步表格和四張圖。表格較寬時可以水平捲動；圖可另開原尺寸檢視。原論文在 `sources/papers/20261123-conference-asr-separation-full-asv-defense-icassp2020.pdf`。

## 從哪裡改參數

Notebook的CONFIG是一個完整輸入字典。

- **D01**：改 `x`、`w`、`b`、`target`、`epsilon`、`alpha`、`steps`。這會直接改變每一步的輸入梯度、候選與投影。
- **D02**：改完整5×5 `spectrogram`。valid的3×3視窗產生九個輸出，每個視窗的排序與加權項都列出。
- **D03**：改九格輸入、權重與PGD參數，觀察已知整條濾波管線時的梯度。這裡的3×3 mean採edge replication，完整9×9矩陣會出現在結果中。
- **D04**：改四筆資料、初始三個w與b、內外步數、`adversarial_weight`與`learning_rate`。每輪重新對當前模型找攻擊，再用原真實標籤做普通GD。
- **D05**：原表20個accuracy保留在`accuracy_percent`。改`comparison_reference`即可更換同欄的比較起點；例如從adversarial換成median。
- **D06**：特徵層尺寸沿原VGG表；`fc_widths`可改最後三層，`include_bias`決定是否計bias，`bytes_per_parameter`決定參數儲存量。計算本身使用float64。

每次Run All會寫出 `antispoof/results-notebook-default.json` 或 `results-notebook-custom.json`，以及 `antispoof/figures/<mode>/` 下的四張圖。

也可直接在這個lab目錄執行：

```bash
python antispoof.py antispoof/inputs-default.json antispoof/results-notebook-default.json
```

完整方程與原文差異在 `antispoof-equations.md`。原片最大化Diff時採加號；小例把目標定為指定類別BCE下降，使用減號，並將兩條候選更新都算出來。
