# Structured Introduction 2015：三個問題與 Structured Perceptron

開啟解壓根目錄的 index.html。兩篇共 201 節、105 張圖、110 題選擇題與 30 題逐步詳解，收錄 77 分 55 秒完整原片、63 頁原稿、講者備註與指定閱讀。

## 執行 Notebook

在解壓根目錄執行：

    python -m pip install -r assets/labs/structuredintro2015/requirements.txt
    python assets/labs/structuredintro2015/run_notebooks.py all

只跑一篇時，把 all 換成 three 或 perceptron。也可以啟動 JupyterLab：

    python -m jupyter lab

| Notebook | 內容 | 當次輸出 |
|---|---|---|
| notebooks/20261122-structuredintro2015-three.ipynb | 計分、翻譯、摘要、排序、AP 與 EBM | runs/structuredintro2015-three/ |
| notebooks/20261122-structuredintro2015-perceptron.ipynb | 幾何更新、收斂界、平均與投票、ramp、保存模型 | runs/structuredintro2015-perceptron/ |

第一本 44 格／22 程式格／9 圖，第二本 34 格／17 程式格／12 圖。每輪保存 run_results.json、完整欄位與表格 CSV、PNG。修改前段 CONFIG 後 Run All；OUTPUT_NAME 決定本輪輸出目錄。同名重跑會更新檔案，要比較兩輪可先另存上一輪目錄。命令列也會保存本次執行後的 Notebook。

## 直接改參數觀察

第一本可改翻譯、摘要與排名權重，以及 AP 相關標籤。CONFIG["ebm"] 另列能量、beta、正確類別、更新步幅、latent 能量與 trellis 的 beta。表格和圖片都從本輪輸入重算。

第二本可改幾何座標尺度、樣本順序、更新輪數、ramp 學習率、投票權重及 tag 預測。saved_seed 可選 11、29、47；saved_test_index 選測試影像。saved_method 可選 exact_perceptron、gibbs5_perceptron 或 conditional_likelihood；前兩者的 saved_estimate 可選 averaged 或 last。選到保存模型後，Notebook 重新列舉 512 個輸出、計算全部分數、機率和逐像素邊際。

## 固定結果與可重算程式

- structuredintro2015_examples.py：12 組原課算例，包含逐筆更新、所有候選、界與平均。
- ebm_examples.py：10 組 EBM 計算，包含能量機率、loss、latent 梯度、24 條 trellis 路徑及 CRF。
- notebook_examples.py：前段 CONFIG 的重算入口；make_figures.py、ebm_figures.py 依當次結果畫圖。
- results.json、ebm-results.json：講義採用的固定結果。
- notebook-results/three、notebook-results/perceptron：已執行預設 Notebook 的輸出副本。
- experiments/output/structured-gibbs-2017/：三個 seed 的資料、權重、逐步紀錄與原實驗結果；Notebook 直接讀這批模型。
- notebooks/custom/：本次作者改參數後的已執行副本，對應 runs/*-custom/。

## 來源

sources/video/ 保存完整錄影；sources/transcripts/ 保存 13 段完整 Audio API 轉錄與 12 段課後問答轉錄。sources/pdf/structuredintro2015-v3.pdf 與 sources/pptx/structuredintro2015-v3.pptx 分別是 63 頁原稿及含 19 份非空備註的原始檔。

sources/papers/、sources/pages/ 與 assets/primary/ 保存各篇指定閱讀及原圖。原頁的符號、索引或版本差異在講義相應推導旁說明。原片從第 12 頁開始；第 1–11、43–63 頁以原稿逐頁整理。

sources/notes/20261122-structuredintro2015-full-coverage.json 列出完整錄影、63 頁原稿和講者備註的段落對照。reports/ 收錄來源閱讀、數值與 Notebook 執行紀錄。
