# NLP 2015：詞、句子與文件的表示

開啟解壓目錄的 index.html，依序閱讀兩篇講義。完整包收錄163節（155節正文）、87張圖、132題測驗與35題逐步詳解；圖旁的原片時間可跳到本地70分57秒錄影。

## 秋季新增的四本 Notebook

    python assets/labs/nlp2015_fall/run_notebooks.py structure
    python assets/labs/nlp2015_fall/run_notebooks.py autoencoder

將主題改為 structure-custom 或 autoencoder-custom，即可執行自訂版；all 會依序執行全部六本。解壓目錄的 run_notebooks.py 也提供同樣的入口。

| 內容 | Notebook |
|---|---|
| 詞階層、Child-Sum、二元樹與兩棵樹的共享梯度 | notebooks/20261123-nlp-fall2015-structure.ipynb |
| 詞與樹的自訂參數版 | notebooks/20261123-nlp-fall2015-structure-custom.ipynb |
| 平面／階層文件重建、attention、完整訓練與生成 | notebooks/20261123-nlp-fall2015-autoencoder.ipynb |
| 三維算例、五維訓練、正向輸入與 tanh 的自訂版 | notebooks/20261123-nlp-fall2015-autoencoder-custom.ipynb |

各步的完整參數、梯度、逐詞機率、CSV 與圖表保存在 assets/labs/nlp2015_fall/runs/。詳細設定請讀 [文件重建與樹模型說明](assets/labs/nlp2015_fall/README.md)。

秋季課表沿用同一份 70:57 錄影，另有 51 頁原稿與 33 份講者備註。新增內容涵蓋 Fu 的有向語意階層、Tai 的 Tree-LSTM、Li 的平面／階層文件重建；兩季原稿與所有錄影段落均有講義落點。

## 執行 Notebook

在解壓後的根目錄執行：

    python -m pip install -r assets/labs/nlp2015/requirements.txt
    python assets/labs/nlp2015/run_notebooks.py all

單獨執行時，把 all 換成 word 或 sentence。也可以啟動 JupyterLab，開啟下列 Notebook，修改前段參數格後選 Run All：

    python -m jupyter lab

| 內容 | Notebook | 當次數值 |
|---|---|---|
| 查表、共享梯度、詞片段、類比與詞類 | notebooks/20261121-word-meaning2015.ipynb | assets/labs/nlp2015/notebook-output/word-run.json |
| DSSM、CLSM、遞迴tensor與文件向量 | notebooks/20261121-sentence-document-meaning2015.ipynb | assets/labs/nlp2015/notebook-output/sentence-run.json |

兩本分別為31格／15程式格／4圖，以及48格／24程式格／6圖。執行後的數值、CSV與圖片都放在 notebook-output；重跑會更新同名輸出。比較兩組參數時，先另存上一輪的資料夾。命令列也會保存本次執行後的 Notebook。

## 可以改哪些值

詞篇的前段參數包含詞表更新學習率、字元片段範例、類別機率，以及自訂類比座標。Berlin−Rome+Italy 的二維座標直接列在 Notebook，改候選向量後可比較內積與cosine排名。

句子／文件篇可改DSSM的分數縮放係數γ、各模型學習率、Paragraph Vector訓練步數與新文件推論步數。每個模型都列出參數、前向中間值與梯度；文件向量另保存1000步預設訓練，以及兩份新文件各200步的推論。

## 原始資料與程式

- assets/labs/nlp2015/nlp2015_examples.py：八組固定算例與逐步計算。
- assets/labs/nlp2015/nlp2015_views.py：依當次數值產生圖表。
- assets/labs/nlp2015/results.json：講義採用的固定預設結果。
- assets/labs/nlp2015/analogy-example.json：另列的自訂二維類比座標。
- sources/video/：完整原片MP4。
- sources/transcripts/：12段OpenAI Audio API轉錄。
- sources/pdf/nlp2015-v4.pdf、sources/pptx/nlp2015-v4.pptx：54頁原稿與35份非空講者備註。
- sources/papers/：本課引用的詞類、DSSM、CLSM、RNTN、Paragraph Vector等原文。
- sources/notes/20261121-nlp2015-full-coverage.json：43段連續原片時間、54頁原稿及講者備註的講義落點。
- sources/notes/20261121-nlp2015-full-recording-identity.json：Flash與MP4的55個章節對照。
- reports/：閱讀、數值與Notebook執行紀錄。

錄影在PTT Demo前後保留約7.5秒過場；講義的查詢清單沿原始講者備註整理。DSSM 2013的共享參數與CLSM 2014實驗的兩套encoder，分別在各模型段落說明。
