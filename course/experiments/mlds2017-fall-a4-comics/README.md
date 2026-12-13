# 2017 秋季 A4：把文字畫進動漫人臉

這個資料夾附兩組實際訓練的條件 GAN、當年兩份公開權重、完整結果與兩本已執行 Notebook。先產圖，再順著 Notebook 看條件、損失、梯度和訓練結果。

原題：[ADL×MLDS 2017 Fall A4](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A4.html)。
本篇主實驗在 2026 年執行，使用原始 2017 資料與題目文字。

## 先跑出四題、二十張圖

在本資料夾開啟終端機，使用 Python 3.12：

~~~bash
python -m pip install -r requirements.txt
python generate.py sample_testing_text.txt --out samples
~~~

原始檔案四行分別是藍髮藍眼、藍髮綠眼、藍髮紅眼、綠髮藍眼，每行產生五張 64×64 JPEG。第一題存成 sample_1_1.jpg 到 sample_1_5.jpg；第四題存成 sample_4_1.jpg 到 sample_4_5.jpg。每一欄沿用同一個噪音，對照條件造成的變化。

在 Bash、Git Bash 或 WSL 可用題目指定的介面：

~~~bash
bash run.sh sample_testing_text.txt
~~~

PowerShell 用上面的 python generate.py 指令即可。run.sh 先取得自己所在的資料夾，以完整程式路徑呼叫 generate.py，再傳入外部給的文字路徑；預設使用 outputs/mismatch.pt。

自訂測試文字採「題號,描述」格式，例如：

~~~text
1,blue hair red eyes
2,aqua eyes purple hair
~~~

主模型的每行需有一個髮色與一個眼色，順序可交換。yellow hair 會對應到資料中的 blonde hair。所有支援顏色列在 models.py 的 HAIR、EYES。

## 兩本 Notebook 怎麼選？

| 檔案 | 會實際做什麼 |
| --- | --- |
| 20261121-mlds2017-fall-a4-comics.ipynb | 逐步重算 WGAN／WGAN-GP／ACGAN，重新解析 33,431 列標籤，載入兩組 4,000 步模型，重生全部測試格、重算像素差與最近原圖距離，跑一個真實小批次 D/G 更新和一個合成影像 CycleGAN 更新 |
| historical-reference.ipynb | 載入當年 _100、_200 權重，重生固定雜訊格、九種條件、內插與缺少條件的例子，實算梯度與負例抽樣，執行完整命令列產圖 |

可以在 Notebook 介面逐格執行，也可以用：

~~~bash
python run_notebook.py
python run_historical_notebook.py
~~~

執行紀錄分別寫入 outputs/notebook-execution.json 與 reference_outputs/notebook-execution.json。兩個入口載入現成權重；完整重訓有下方獨立指令。

## 原始資料是怎麼進入實驗的？

[原題資料夾](https://drive.google.com/drive/folders/1bXXeEzARYWsvUwbW3SA0meulCR3nIhDb) 提供 faces.tar.gz、tags_clean.csv、sample_testing_text.txt。

標籤有 33,431 列，原始影像也有 33,431 張，全部 ID 對得上。本次解碼的 11,421 張原圖都是 96×96 RGB。主實驗只保留剛好一個已知髮色及一個已知眼色的 11,418 筆，再依 seed 20171214 切成 10,276 張訓練與 1,142 張驗證。

| 標籤情形 | 筆數 |
| --- | ---: |
| 一個髮色、一個眼色 | 11,418 |
| 沒有髮色、沒有眼色 | 16,036 |
| 一個髮色、沒有眼色 | 2,419 |
| 沒有髮色、一個眼色 | 825 |
| 其餘或多個顏色 | 2,733 |

保留標籤是圖片的條件，不是人工重新標注的眼睛區域。preview 中可見人物側臉、眼睛遮住、非正面和裁切偏移，這些會影響顏色控制。

preprocessing 是 RGB、Pillow bilinear 縮到 64×64，再以 uint8 保存；取 batch 時轉成 float32 並算 x/127.5−1。12 種髮色與 11 種眼色合成 23 維 one-hot；132 個組合中有 128 個出現在所選資料。

data/tags_clean.csv、manifest-full.json、profile.json、split.npz 保存來源標籤、選取清單與實際切分。包內另保留 54 張來源預覽，以及最近鄰圖組用到的 12 張影像。完整影像快取由 prepare_data.py 重建。

## 主模型與兩組比較

G：文字 23→16，加上 z 的 100 維，得到 116 維；全連接到 128×4×4，再經 64、32、16、3 通道的反卷積，輸出 64×64。G 有 413,283 個參數。

D：影像依序經 16、32、64、128 通道卷積，到 128×4×4；文字 23→16，廣播至 4×4 後串接，再用 1×1 卷積整合，最後輸出一個線性分數。D 有 194,033 個參數。

| 設定 | 兩組共同設定 |
| --- | --- |
| 初始權重 seed | 20171214 |
| 訓練批次與 z 的 seed | 20171215 |
| 錯配條件 seed | 20171216；另外一個亂數產生器 |
| 評估 z 的 seed | 20171231 |
| Batch | 32；對訓練影像均勻、有放回抽樣 |
| Optimizer | Adam；lr=0.0002，betas=(0.5,0.999) |
| 更新預算 | 4,000 次 D；每次 D 後兩次 G，共 8,000 次 G |
| Checkpoint | 固定最後第 4,000 步 |
| 執行環境 | CPU、2 threads；Python 3.12.14、torch 2.15.0+cpu、NumPy 2.5.4 |

matched：D loss = 0.5·mean[(real−1)²] + 0.5·mean[fake²]。

mismatch：D loss = 0.5·mean[(real−1)²] + 0.25·mean[fake²] + 0.25·mean[wrong²]。

兩組 G loss 都是 0.5·mean[(fake−1)²]。wrong 使用同一張真圖配另一個觀察過、且髮色／眼色組合不同的文字。兩組的初始化、資料抽樣與噪音序列相同。

D 更新時 G.eval()，生成影像在 no_grad 中完成；G 更新時 G.train()、D.eval()，凍結 D 的參數，保留從 D 輸入接回 G 的計算路徑。

## 實際結果

| 指標 | matched | mismatch |
| --- | ---: | ---: |
| 驗證真圖／正確文字分數 | 0.500739 | 0.528437 |
| 同圖／錯誤文字分數 | 0.488890 | 0.329480 |
| 配對差距 | 0.011849 | 0.198957 |
| 同文字換噪音 L1 | 0.234937 | 0.172104 |
| 同 z 換眼色 L1 | 0.008923 | 0.072967 |
| 同 z 換髮色 L1 | 0.041477 | 0.229532 |
| 最近訓練影像平均 MSE | 0.179069 | 0.172790 |

L1 單位是 [-1,1] RGB 平均絕對差。換噪音取每列五份 z 的十種兩兩配對，再平均四列；換眼色取前三列的三種配對、固定同欄 z；換髮色比較第一與第四列、固定同欄 z。

validation matching gap 在全部 1,142 張驗證圖上計算。兩組各自的 D 用相同驗證圖、相同錯配條件。觀察同一個 D 對正配／錯配的差距，再連同生成格判讀。

mismatch 的髮色變動較明顯，紅眼條件也讓圖像偏紫、偏亮；藍眼與綠眼仍很相近，五官與輪廓有噪點。全部 40 張主輸出都在 figures 與 Notebook，七個訓練階段也保留。noise L1 變小表示固定文字下的像素變動減少，判讀時一起看人物形狀和姿勢。

最近鄰原實驗搜尋全部 10,276 張訓練圖，以 64×64、[-1,1] RGB 的像素 MSE 排序。Notebook 用保存的最近圖重算每個距離；要重新搜尋全部訓練圖，先用 prepare_data.py 重建 images.npy，再呼叫 train.nearest_training_images。完整結果含 20 個 ID 與各自距離，標籤不進入搜尋公式。

## 一個 batch 裡真的改了什麼？

~~~bash
python fresh_batch.py
~~~

載入 mismatch 權重，另建 Adam 狀態，對包內八張真圖做一次 D、兩次 G，印出三個 D 分量、兩次 G loss、梯度與權重變化。八張來自最近原圖快取；完整主訓練的取樣規則見上表。這個範例在記憶體更新，原有 checkpoint 保留。

若 D 參數凍住，D 對影像輸入的微分仍會傳到 G。historical-reference.ipynb 另用 Gθ(z)=θz、D(x)=0.3x 的簡例，把 G 梯度算成 −0.105。

## 重建原始資料與重訓

~~~bash
python prepare_data.py --download
python train.py --steps 4000 --batch 32 --out outputs-retrained
~~~

已經有原始資料時：

~~~bash
python prepare_data.py --source /path/to/original-data
~~~

新訓練結果放在 outputs-retrained，含兩個 .pt、兩個陣列檔、每組 history 及完整 results.json。要用自己的 checkpoint 產圖：

~~~bash
python generate.py sample_testing_text.txt --checkpoint outputs-retrained/mismatch.pt --out samples-retrained
~~~

用保存結果重畫格子與曲線：

~~~bash
python make_figures.py
python probe.py
~~~

目前這兩個繪圖入口讀取 outputs；比較新實驗時，可在自己的副本中把新結果放入 outputs，保留原包作對照。

## 當年公開模型的條件控制

來源：[thtang/ADLxMLDS2017/hw4](https://github.com/thtang/ADLxMLDS2017/tree/master/hw4)。
reference_assets 附原程式、五頁報告、Apache 2.0 授權、原顏色頻率及兩份 checkpoint。每個生成器有 3,766,083 個參數。

~~~bash
python historical_reference.py sample_testing_text.txt --checkpoint 100 --seed 20171214 --output reference_outputs/my-samples
python historical_reference.py sample_testing_text.txt --checkpoint 200 --seed 20171214 --output reference_outputs/my-samples-200
~~~

原 generate.py 對缺少的髮色或眼色，選該已知條件下的最高頻搭配。例如 red hair 補 red eyes（223 筆），black eyes 補 black hair（141 筆）。本入口保留這個行為；主模型的 generate.py 使用完整髮色／眼色條件。

| 來源 | 留下的設定 |
| --- | --- |
| 原五頁報告 | 250 epochs，討論 D:G=1:1 與 1:3，六倍資料增強 |
| 公開 train.py | 300 epochs，每一次 D 後五次 G，Adam 0.0002 |
| 公開 generate.py | _100 權重、五份預選 z |
| 本篇歷史 Notebook | _100、_200 權重，seed 20171214 新抽五份 z，完整顯示全部格子 |

圖表用原檔名 _100、_200 識別權重。原報告與公開程式的 epoch／存檔條件有版本差異。原 D 的四項 BCE、歷史 G 的 [0,1] 輸出，與主實驗的三項 least-squares、[-1,1] 輸出，分別列在兩本 Notebook。

## Bonus：動漫到真人的 CycleGAN

bonus_cycle.py 實作 G、F、D_A、D_B、least-squares adversarial、兩向 cycle、identity，以及容量 50 的歷史假圖 pool。

~~~bash
python bonus_cycle.py smoke
~~~

這個入口用合成數值影像，實際做一次四個網路的更新。保存的 loss 為兩向 adversarial + 10×兩向 cycle + 5×兩向 identity；合計約 18.248640。它讓你逐項檢查梯度與公式。

使用自己的動漫及 [CelebA 官方資料](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)，將兩域圖片各放入 trainA、trainB：

~~~bash
python bonus_cycle.py train --anime cycle-data/trainA --real cycle-data/trainB --out bonus-run --epochs 200 --size 128 --base 32 --blocks 6
python bonus_cycle.py translate bonus-run/cycle.pt input-anime.png output-real.png
~~~

有 CUDA 時加 --device cuda；先用 --max-steps 10 試跑一次資料讀取與運算時間。保存的 bonus 結果來自合成影像單步更新；真人域完整訓練由 train 入口執行。

CelebA 原頁列 202,599 張影像、10,177 個身分、40 個二元屬性與 5 個 landmarks。資料由官方頁取得，使用條件也列在該頁。這份包附訓練與推論程式，CelebA 影像另行取得。

## 五頁報告與原規定

report.pdf 依原題最多五頁的限制，整理模型、改進方法、實驗設定與結果。make_report.py 是可修改的來源；以 reportlab 與 TrueType 中文字型重建。

原題的 report 三項各占 2%，程式占 4%，special mission 占 2%，peer review 占 6%。原題 34 頁保存副本已收在 original_slides/a4-original.pdf。第 32 頁指定限時任務：2017/12/18–12/24 23:59 在 hw4/early/ 放五張紅髮綠眼圖片。正式截止是 2017/12/31 23:59:59 UTC+8；每題五張64×64 JPEG，run.sh須在10分鐘內完成產圖並固定seed。互評分別評文字符合度與真實感，各1–5分，依此順序以逗號分開。

## 來源

- [原課表](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html)：A4 Release 2017/12/14，Due 2017/12/31。
- [Reed et al., 2016 v2](https://arxiv.org/abs/1605.05396v2)：文字條件、匹配負例、GAN-INT。
- [Mao et al., LSGAN v3](https://arxiv.org/abs/1611.04076v3)：least-squares 目標；本實驗 a=0,b=1,c=1。
- [Goodfellow et al., 2014 v1](https://arxiv.org/abs/1406.2661v1)：minimax、non-saturating 梯度。
- [Zhu et al., CycleGAN v1](https://arxiv.org/abs/1703.10593v1)：雙向重建、identity、70×70 PatchGAN、image pool 與失敗案例。
- [thtang 當年公開實作](https://github.com/thtang/ADLxMLDS2017/tree/master/hw4)：原模型、程式與報告。


## 原題投影片與三組目標算例

主 Notebook 第 3A 節實際算出 WGAN 裁切更新、WGAN-GP 插值/懲罰/參數梯度，以及 ACGAN 的來源與分類目標。GP 使用 create_graph=True 保留輸入梯度的計算圖，再由 backward 得到 critic 參數的梯度；ACGAN 也用 autograd 計算兩個 logit 的導數。

~~~bash
python original_slides_math.py
~~~

原題完整 PDF、三篇原論文、三張 Notebook 使用的原頁與精確來源資訊都在 original_slides/。原投影片第17頁的插值與符號依WGAN-GP原文更正；第16頁紅字BN修訂及第20頁ACGAN log-likelihood完整納入講義與Notebook。
