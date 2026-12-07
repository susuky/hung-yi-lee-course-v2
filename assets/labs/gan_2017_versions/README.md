# GAN：從序列生成到模型評估

解壓後開啟 [index.html](index.html)，可閱讀十篇完整講義、放大原圖並回答 443 題。每篇保留原課與不同錄影的時間入口。

## Notebook

1. [companion.ipynb](experiments/improved-gan-2017/companion.ipynb)
2. [gan_energy_2018_follow_along.ipynb](experiments/gan_energy_2018_follow_along.ipynb)
3. [gan-stacking-ensemble-2018.ipynb](notebooks/gan-stacking-ensemble-2018.ipynb)
4. [gan_unsupervised_conditional_2018.ipynb](experiments/gan_unsupervised_conditional_2018.ipynb)
5. [mlds2017-gan-short-follow-along.ipynb](experiments/mlds2017-gan-short-follow-along.ipynb)
6. [gan_english2021_part34_follow_along.ipynb](experiments/gan_english2021_part34_follow_along.ipynb)
7. [gan_english2021_follow_along.ipynb](experiments/gan_english2021_follow_along.ipynb)

## 改參數後重跑

在解壓後的根目錄執行：

```sh
python -m pip install -r requirements.txt
python run_notebook.py --input notebooks/gan-stacking-ensemble-2018.ipynb
```

把 `--input` 改成上面任一本的路徑。筆記原有的表格與圖已保留；重跑會存回該本，另存則加上 `--output notebooks/my-run.ipynb`。

實驗資料、模組與既有小型實作包都保留原目錄。
