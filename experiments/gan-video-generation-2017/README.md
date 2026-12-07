# 影片生成：從四幀過去算出下一幀

這份實作把講義中的小例子與五組完成訓練的模型放在一起。先跑 Notebook，再改機率、展示 seed、評估 seed、預測長度與語音損失權重，就能看到圖與數字如何跟著改變。

## 開始操作

解壓縮後，進入 gan-video-generation-2017 資料夾。使用 Python 3.12：

<pre>python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_notebook.py</pre>

程式會執行全部 26 個程式區塊，更新 video-generation.ipynb，並寫出 notebook-default-run.json。你也可以在 Jupyter 或 VS Code 開啟 Notebook，選擇安裝上述套件的 Python，依序執行各格。

macOS／Linux 的虛擬環境 Python 路徑使用 .venv/bin/python。Notebook 的工作目錄請設在本資料夾，core.py 和 results 應位於旁邊。

## 先看哪些結果

1. 相同過去的左右兩個合法未來：MSE 最佳解是條件平均；L1 在部分像素留下整段同分區。
2. GDL：模糊、反相與平移會得到不同結果。反相可保持相同梯度幅度。
3. 相同顯示 loss 的兩條計算路徑：保留 D 對輸入的導數時，梯度能回到 G；切斷分數後，G 的梯度變成零。
4. 一次完整 D／G 更新：列出各項 loss、對抗梯度範數及兩步的參數位移。
5. Mask 分母：相同活動像素誤差，除以全部像素和除以活動像素會產生不同 PSNR。
6. 三組 3,000 步模型與兩組 MSE 起始、再做 1,500 步的模型。保留黑背景、模糊、清楚但停滯等實際結果。
7. Pixel shuffle 的八個數字、VGG feature loss 的分母、語音軌跡矩陣 R，以及 autograd／有限差分。

## 改參數重算

<pre>.venv\Scripts\python run_notebook.py --changed</pre>

這次會產生 video-generation-changed.ipynb，使用：

| 參數 | 原設定 | 改參數版本 | 影響 |
|---|---:|---:|---|
| PROB_RIGHT | 0.5 | 0.7 | 解析風險曲線與條件平均 |
| DISPLAY_SEED | 6712 | 2026 | 新的三個展示情境與指定目標路徑 |
| EVAL_SEED | 6712 | 2601 | 重新產生 160 個評估情境 |
| ROLLOUT_STEPS | 16 | 8 | 遞迴輸出與目標路徑長度 |
| MASK_ACTIVE | 10 | 20 | 活動像素比例與 PSNR 差值 |
| OMEGA | 0.3 | 1.0 | 語音範例的對抗項比例 |

附帶模型是在左右各半的資料生成規則下訓練；PROB_RIGHT 控制第一個解析例子。訓練規則寫在 core.py 的 make_batch。

## 自己訓練

在本資料夾執行：

<pre>.venv\Scripts\python train.py --steps 3000 --seed 2017 --output results/my-reference</pre>

三組 G 使用相同初始化與相同 minibatch：MSE、L1+GDL、L1+GDL+0.05 adv。G 有 8×8／16×16 兩尺度；D 每尺度接收四幀過去加一張候選。Batch 32，Adam 3e-4，betas=(0.5,0.999)，CPU 兩個運算執行緒。完整設定、每 250 步的記錄與最終模型保存在指定 output。

重現附帶 reference/MSE 的後續比較：

<pre>.venv\Scripts\python train_warm_start.py --steps 1500 --output results/my-warm-start</pre>

這支程式從 results/reference/models.pt 讀取已訓練 3,000 步的 MSE G，複製給兩組，重新建立 Adam，對抗組另初始化 D。指定的 --output 實際控制輸出資料夾。

## 固定評估集的已執行結果

評估 seed 6712，共 160 個情境。Expected MSE 對左右兩個合法下一幀各給一半權重；Nearest MSE 選離預測最近的合法候選。以下均為最細的 16×16 輸出，灰階範圍 −1 到 +1。

| 模型 | G 總更新次數 | Expected MSE | Nearest MSE |
|---|---:|---:|---:|
| MSE | 3000 | 0.07417623 | 0.06463610 |
| L1+GDL | 3000 | 0.14062494 | 0.14062488 |
| L1+GDL+adv | 3000 | 0.14062130 | 0.14061762 |
| MSE → L1+GDL | 4500 | 0.14061418 | 0.14060338 |
| MSE → L1+GDL+adv | 4500 | 0.13618872 | 0.00251161 |

三個展示例由另一個 make_batch(3, 6712) 呼叫產生。後續對抗模型的最近候選誤差很低；展示 rollout 約在第 4–16 步停在相近位置。MSE 後段出現條紋與棋盤狀紋理。請對照 figures/15-trained-rollouts.png 與 figures/19-warm-start-rollouts.png。

## 檔案

- video-generation.ipynb：原設定、已執行的完整 Notebook。
- video-generation-changed.ipynb：改參數後的執行結果。
- core.py：資料生成、模型、損失、梯度示例、評估與 rollout。
- train.py、train_warm_start.py：兩輪訓練。
- run_notebook.py：執行原設定或 changed 版本。
- make_figures.py、make_extra_figures.py：產生講義的 21 張實算圖。
- figures：所有圖與對應 JSON 數值。
- results/reference、results/warm-start：設定、完整記錄點與五組模型權重。
- SOURCE_NOTES.md：原課與四篇論文的連結、版本與實作對照。
- environment.json：本次完成執行的 Python／套件版本。

