# 2017 模仿學習跟做

從此資料夾開啟 imitation-learning-follow-along.ipynb，執行全部儲存格；或直接執行：

    python -m pip install -r requirements.txt
    python mechanisms.py --output results
    python figures.py --results results --figures figures

九組實驗：BC/DAgger、錯誤累積、線性IRL/structured hinge、未來回報、表格GAIL、GCL importance sampling、gradient reversal、one-shot attention、多技能互資訊。

results/results.json 是作者實跑數值，內含所有種子、預算、超參數與分母。results/corridor-test-rollouts.npz 保存每回合狀態／動作／標籤；results/one-shot-tests.npz 保存三種地標數共6,000個新場景。兩個 .pt checkpoint 可直接重評。

Notebook 重新訓練並將輸出寫到 notebook-results 和 notebook-figures。GAIL 使用已知有限MDP的精確解；one-shot 使用最終示範狀態的幾何attention；多技能直接最小化JS與code預測loss。每項與原論文的架構／資料設定在講義中分開列出。

已執行環境：Python 3.12.14、PyTorch 2.15 CPU、NumPy 2.5.4、Matplotlib 3.11.2，單執行緒。
