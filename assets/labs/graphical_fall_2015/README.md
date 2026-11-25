# 2015 秋季：圖模型與 Gibbs Sampling

開啟整包最外層的 index.html，依序閱讀「局部分數與模型訓練」、「Gibbs 實作」、「Gibbs 為什麼抽得對」。三篇保留 159 節正文、99 張圖、120 題選擇題與 36 題完整演算；原片、53 頁原稿、PowerPoint 備註和逐頁／逐章索引都在包內。

## 重跑範例

在解壓後的最外層開啟終端機，安裝 Python 套件：

```bash
python -m pip install -r requirements.txt
```

六本 Notebook 都已保存執行結果。可以用 JupyterLab 開啟，也可以用下面的指令重跑：

```bash
python run_notebooks.py factors
python run_notebooks.py practice
python run_notebooks.py theory
python run_notebooks.py factors-custom
python run_notebooks.py practice-custom
python run_notebooks.py theory-custom
```

重跑全部六本可用 `python run_notebooks.py all`。指令使用當前 Python 環境，表格和圖會寫回各自的 Notebook。

| 內容 | 預設 Notebook | 已執行的自訂 Notebook |
| --- | --- | --- |
| 因子圖、MRF、特徵與訓練 | `notebooks/20261123-graphical-fall-2015-factors.ipynb` | `notebooks/20261123-graphical-fall-2015-factors-custom.ipynb` |
| 抽樣、混合、退火與影像 | `notebooks/20261123-graphical-fall-2015-practice.ipynb` | `notebooks/20261123-graphical-fall-2015-practice-custom.ipynb` |
| 城市旅行、轉移矩陣與完整證明 | `notebooks/20261123-graphical-fall-2015-theory.ipynb` | `notebooks/20261123-graphical-fall-2015-theory-custom.ipynb` |

## 改哪些參數？

- factors：局部表格、one-hot 權重、C、L2、六筆 spin 訓練輸入。
- practice：Gaussian 相關、九格影像權重、溫度排程、長鏈與圖片實驗。
- theory：兩位元 joint、抽樣輪數、seed 與三種慢混合 epsilon。

在 Notebook 的 CONFIG 格修改參數後執行 Run All。factors／practice 的 `training_mode="saved"` 讀取講義中的全量訓練結果；改為 `"rerun"`，就依 CONFIG 重新訓練、抽樣與推論。兩本自訂版已採用 rerun，並保留這次實驗的輸入、權重更新、亂數與軌跡。

輸出在 `runs/graphical-fall-2015/<lesson>/<output_name>/`，包含可逐列查看的 CSV、數值結果和圖。核心程式在 `assets/labs/mrf_gibbs_2015/`、`assets/labs/gibbstheory2015/`；秋季 Notebook 的連接程式在 `assets/labs/graphical_fall_2015/`。

四格影像以黑色 −1、白色 +1 表示，上排 y₃、y₄，下排 y₁、y₂。程式索引從 0 起算；原課的 y₁…y₄ 對應程式 0…3。講義會把原課資料和新增的可重算輸入各自標清楚。

## 查原片或原稿

圖說可跳到相應原片時間。每篇末尾的逐頁索引保留完整原稿文字和講者備註；逐章索引則連回原片及對應段落。選擇題可直接作答，展開解析後可回到相關正文。點圖可放大，按 Escape 返回。
