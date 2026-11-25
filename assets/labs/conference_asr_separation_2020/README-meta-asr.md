# 把 MetaASR 的兩層更新跑完

開啟 `notebooks/meta-learning-low-resource-asr-2020.ipynb`，依序執行。`-custom` 版已換成另一組初值、步長、CTC 目標與 checkpoint 加權方式。

六題由 CTC 路徑開始，接兩個任務的 MAML 梯度，再把共享 encoder、語言頭、inner update、query gradient 和 outer update 展開。最後追完每個 checkpoint 的目標適應，並逐格讀原片與論文的三份實驗表。

數值模組只需 Python 與 NumPy；圖表另需 Matplotlib。從專案根目錄執行：

```bash
python assets/labs/conference_asr_separation_2020/meta_asr.py --mode default
python assets/labs/conference_asr_separation_2020/meta_asr.py --mode custom
```

要改例子，編輯 `meta_asr/inputs-default.json` 或在 Notebook 的參數格複製設定後修改。M02／M04 的 support/query Hessian 保持對稱正定；M03 的輸入格式為每個語言兩組資料及一個輸出頭。所有局部初值、樣本與步長都在 JSON，沒有另外下載訓練資料。

原始實驗表集中在 M06，保留 2020 原片與 arXiv v1 的各自數字。可改 `reference` 選 Multi 或 random，以及 `focus_target` 選觀察語言。計算規則與所有梯度寫在 [完整方程](meta-asr-equations.md)。

閱讀 [原論文 PDF](../../../sources/papers/20261123-conference-asr-separation-full-meta-asr-icassp2020.pdf) 第 2–4 頁，可以把共享 encoder、FOMAML、cross-validation 與原始結果逐項接回來。
