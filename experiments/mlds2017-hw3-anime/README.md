# 2017 HW3：動漫人臉條件 GAN

解壓後進入本資料夾。先用已訓練的兩組權重產圖，再把同一文字、同一噪音的結果並排。

```bash
python -m pip install -r requirements.txt
python mechanics.py
python generate.py sample_testing.txt --output samples
python generate.py sample_testing.txt --model outputs/matched.pt --output samples-matched
```

四筆文字各產生五張 64 × 64 JPEG。檔名沿用原測試文字 ID，例如 `sample_1_1.jpg`。預設使用 `outputs/mismatch.pt`；生成時 seed 為 700。教學對照圖使用 seed 901，因此第一次用預設入口得到的圖會是另一組固定噪音。

## 跑 Notebook

以 Jupyter 開啟 `mlds2017-hw3-follow-along.ipynb`，選已安裝 requirements 的 Python 環境。依序執行會讀取資料、展示兩組結果、重算形狀與目標函數、重新產生 20 張圖片。最後一格將 `RUN_TRAINING` 改為 True 才重新訓練。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| models.py | G、D、文字顏色解析、平方損失 |
| train.py | 兩組相同起始權重與隨機序列的訓練 |
| generate.py | 原作業測試文字檔到五張圖片 |
| mechanics.py | 張量形狀、目標導數、BGAN 分布比與一步更新 |
| data/manifest.json | 68 張原圖的 ID、標籤與來源 |
| data/images/ | 68 張原圖 |
| outputs/matched.pt | 只用真假配對的權重 |
| outputs/mismatch.pt | 加入文字／圖片錯配的權重 |
| outputs/results.json | 全部設定、訓練觀察與最終數值 |
| figures/ | 原始資料、兩組生成圖、演化與數值曲線 |
| report-template.md | 以成對比較安排的報告草稿 |

## 這次實驗

原作業資料約 33.4k 組；本配套從公開保存的 200 張作業圖片，按原 tags_clean.csv 的 ID 配對，取出同時有單一髮色和單一眼色的 68 張。其中 ID 39 裁到衣物與身體，畫面沒有頭髮與眼睛；下一輪可移除或重裁，兩組一起使用新集合。本次 68 張全部用來訓練兩個小模型；各組都抽同樣的資料與噪音序列。負例總權重固定為 0.5，錯配組把其中一半分給兩種 mismatch。

每組 D 2,000 次、G 4,000 次更新。batch 32、有放回抽樣、Adam lr 0.0002、betas=(0.5,0.999)，噪音 100 維，條件 23 維。G 413,283 參數，D 194,033 參數。資料像素用 RGB bilinear resize 到 64×64，再縮放到 [-1,1]。

| 量 | 僅真假配對 | 加入錯配 |
| --- | ---: | ---: |
| D 正確／錯誤文字分數差 | 0.087662 | 0.468932 |
| 固定條件、不同 z 的平均 L1 | 0.090511 | 0.245592 |
| 固定 z、不同條件的平均 L1 | 0.161317 | 0.416749 |
| 最接近原圖的平均 MSE | 0.257442 | 0.232169 |
| CPU 執行秒數 | 285.20 | 371.07 |

錯配組對紅、黑、粉紅髮的反應較清楚；眼睛邊界與顏色仍模糊，藍／綠髮的分離也較弱。把 `figures/02-matched.webp` 與 `figures/03-mismatch.webp` 並排閱讀，便能看到數值對應的圖像差異。

## 重新訓練

```bash
python train.py --out outputs-rerun --steps 2000 --batch-size 32
```

新權重寫入 outputs-rerun；生成時加 `--model outputs-rerun/mismatch.pt`。訓練使用 CPU 與兩條運算執行緒，初始化 seed 202610、訓練 seed 202611、錯配 seed 202612。圖像評估使用 seed 901；六種條件共用五個 z。

## 環境

原作業的 GAN 指定 TensorFlow r1.0；本配套實跑環境為 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4。requirements.txt 使用 PyPI 發布版 torch==2.15.0（實跑套件帶 +cpu 標記），其餘列出實際安裝的套件版本，含 Notebook 與繪圖套件。

## 來源

- [原課頁 HW3](https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS17.html)
- [官方 32 頁作業投影片](https://docs.google.com/presentation/d/1Ea4ywtR5jwiGs-LLkKaaKazxZA37l88vBpjRg7meTB8/edit)
- [Reed et al.：Generative Adversarial Text to Image Synthesis](https://arxiv.org/abs/1605.05396v2)
- [Hjelm et al.：Boundary-Seeking GAN，2017 v1](https://arxiv.org/abs/1702.08431v1)
- [公開保存的作業圖片](https://github.com/wchliao/anime_face)
- [公開保存的原標籤](https://github.com/chenchc/MLDS2017/blob/master/hw3/data/tags_clean.csv)
