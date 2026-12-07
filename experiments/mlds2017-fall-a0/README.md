# Fashion-MNIST：ADL × MLDS 2017 Fall A0

## 跑起來

使用 Python 3，先安裝套件：

    python -m pip install -r requirements.txt

以 Jupyter 開啟 fashion-mnist-follow-along.ipynb。Notebook 會重新讀取完整原始資料、載入三個選定 checkpoint、重算 30,000 筆預測並生成 notebook-output/predictions.csv。本文實測環境是 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4；CPU 使用兩條 threads。

重新訓練全部三組：

    python fashion.py train --data data --output my-results --epochs 12 --batch-size 256 --seed 20170914 --threads 2

只讀測試圖與 CNN 權重，輸出 CSV：

    python fashion.py predict --checkpoint results/cnn-best.pt --images data/t10k-images-idx3-ubyte.gz --output predictions.csv

## 實驗設定與結果

從官方 60,000 張訓練圖分層抽出 5,000 張 development（每類 500），55,000 張用於更新。Linear、MLP、CNN 各跑 12 輪，Adam lr=0.001，batch=256，seed=20170914。每組保存 development accuracy 最好的第一輪，再由 development 選模型，最後評估全部三組。

| 模型 | 參數 | 選定 epoch | development /5000 | test /10000 |
|---|---:|---:|---:|---:|
| Linear | 7,850 | 12 | 4,253 | 8,418 |
| MLP | 109,386 | 11 | 4,428 | 8,762 |
| CNN | 105,866 | 11 | 4,536 | 8,979 |

CNN 被 development 選定。完整每輪 loss/accuracy、全部預測與信心值在 results/results.json；三個 checkpoint 與 CSV 均保留。左圖 training loss 是各 batch 更新當下的平均，development 在每輪結束後測量。

## 原作業與資料來源

原作業 2017/9/14 發布，9/17 中午（台灣時間）截止，public testing accuracy 要達 0.85。輸出為 id,label，id=0..9999，label=0..9。原 A0 提供訓練圖、訓練標籤、測試圖。此包從 Zalando 官方 GitHub 取相同格式的 Fashion-MNIST 四個原始檔，另含測試標籤，供完整 10,000 張本機評分。本文的 test 指整份官方測試集；2017 public leaderboard 的分數與門檻保留原課堂定義。

A0 PDF/PPTX 與 GitHub PDF/PPTX 收在 sources/。GitHub 投影片是 2017 課程的繳交流程：private ADLxMLDS2017 repository、助教 collaborator ADLxMLDS、繳交 URL、clone/add/commit/push。教育方案與畫面按 2017 原資料保存。

- A0: https://docs.google.com/presentation/d/1wDkt52UAdVyjhkSAGcvk8O9ZxjDvUNWlt3vHqSF1kWM/edit
- GitHub: https://docs.google.com/presentation/d/15t3B_MZF8Daj1FCco3-cczGk5qMvi-Ih3f2eUcKAftg/edit
- 原課表: https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html
- 資料: https://github.com/zalandoresearch/fashion-mnist

資料的 MIT 授權完整保存在 data/LICENSE。三個模型與教學例子由這份講義提供。
