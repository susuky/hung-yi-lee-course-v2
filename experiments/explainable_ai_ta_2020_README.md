# Explainable AI 2020 跟做包

先把整個 ZIP 解壓，保留 experiments 資料夾裡的 Python 與 Notebook。Notebook 會載入同一資料夾的 explainable_ai_ta_2020.py。

## 安裝與開啟

在解壓後的根目錄開啟終端機，執行：

```console
python -m pip install numpy torch matplotlib jupyterlab
python -m jupyterlab
```

開啟 experiments/explainable_ai_ta_2020.ipynb，選 Python kernel，再按 Run All。12 組實驗會依序顯示數字與圖片。每個 code cell 最上方都有可修改的參數；先記下預測，再改一個值重跑。

## 只跑 Python

```console
python experiments/explainable_ai_ta_2020.py
```

圖會寫到 assets/experiments/explainable-ai-ta-2020/，完整數值寫到 sources/notes/20261120-explainable-ta2020-experiment-results.json。程式會建立所需資料夾。

使用 CPU。資料在程式內建立，包含課堂 LRP 手算網路、人工表示、attention 算例與已知的一維雙峰密度。執行紀錄使用 PyTorch 2.15.0+cpu、NumPy 2.5.4；Notebook 已含預設輸出。

## 對照原課

- 影片：https://www.youtube.com/watch?v=LsdiOt0wiWM
- 主投影片：https://docs.google.com/presentation/d/1oWsL_Yxp0P_l3OsiwMFOmVz02ZZJb86yYcndbUSL7Kc/edit
- JEM 詳解：https://docs.google.com/presentation/d/1b0ilhvcSV44bCyj6OxkpCvQA12VrZ1FiO51GcQxvPWw/edit
