# A2：讓模型看完影片，再把發生的事說出來

這份配套把原作業的 S2VT、attention、scheduled sampling、beam search 與 BLEU 接成可以實際跟做的流程。打開 Notebook，就能從三支影片的原幀與 80×4096 特徵開始，生成句子、做一次參數更新，再比較正常影片與全部配錯影片的結果。

課題依 **ADL×MLDS 2017 Fall A2**；模型實跑使用 **官方 MLDS 2018 HW2-1 資料**。下載包保留資料年份、原始評分程式、選模設定與逐支影片輸出。

## 開始跟做

在此資料夾使用已安裝 PyTorch 的 Python 環境。建立新環境時：

    python -m venv .venv

Windows PowerShell 啟用環境：

    .venv/Scripts/Activate.ps1
    python -m pip install -r requirements.txt

在 VS Code 或 Jupyter 開啟 [mlds2017-fall-a2-follow-along.ipynb](mlds2017-fall-a2-follow-along.ipynb)，由上往下執行。也可以直接從命令列執行整份 Notebook：

    python run_notebook.py

執行後，notebook-output 會留下實際重算的表、test／peer／special 文字檔，以及含全部輸出的 Notebook。

想先生成句子：

    python predict.py example_data notebook-output/test.csv notebook-output/peer.csv

每行都是 video_id,caption，沒有表頭。配套有 100 個 test ID 與 3 個 peer 介面示範 ID；peer 迴圈依清單長度執行。這三個 peer 例子使用已附的測試特徵，目的是實際跑通提交介面。

五支 special 介面示範：

    python special_predict.py example_data notebook-output/special.csv

special_id.txt 記錄本包選的五支影片。原 2017 special mission 的指定名單由當時的表單發放；本包名單的來源與用途記在 [results/example-package.json](results/example-package.json)。

## 這個資料夾怎麼讀

| 檔案／資料夾 | 從這裡學什麼 |
|---|---|
| core.py | 兩個 LSTM、attention、teacher forcing、逐步生成與兩版 BLEU |
| mechanics.py | attention 權重與梯度、scheduled sampling 輸入軌跡、一次 Adam 更新、beam 小樹 |
| train.py | 每輪抽字幕、訓練、development 選模、最後生成 train／dev／test 句子 |
| predict.py、special_predict.py | 原作業三參數／兩參數介面 |
| analysis.py | 每個 clipped count、reference 長度、固定句子與配錯影片 |
| compare.py | 六個 checkpoint 與三種解碼方式，在同一批 100 支影片上比較 |
| data/data.json | 1300／150／100 切分、詞表、所有字幕與固定抽句次序 |
| example_data | 100 支 test、8 支 train 單批更新、3 個 peer 介面例子的特徵 |
| examples | 鋼琴、狗與藍球、倒米三支原始短片及五幀圖條 |
| results | 訓練曲線、選定模型、逐支句子與實驗數值 |
| figures | 八張結果圖 |
| sources | 原投影片、官方 evaluator 與四篇原論文 |
| report-template.md | 將架構、數字、錯誤例子整理成報告 |

## 資料與詞表

[官方 2018 HW2-1 壓縮檔](https://drive.google.com/file/d/1RevHMfXZ1zYjUm4fPU1CfFKAjyMJjdgJ/view) 有 1,450 支 training 影片與 100 支 testing 影片。本次從原 training 中，以 seed 20171028 分出 1,300 支 train、150 支 development。

| split | 影片 | 字幕 |
|---|---:|---:|
| train | 1,300 | 21,735 |
| development | 150 | 2,497 |
| test | 100 | 1,674 |

每支影片提供 80×4096 特徵。原壓縮檔為 float64；模型讀取時轉 float32，包內特徵也保存為 float32。沒有額外做 feature scaling。圖條是本配套從原始短片另選五個時刻，模型則使用官方 80 個特徵位置。

詞表只統計 train 字幕，先按頻率，再按字母排序；詞頻至少 3，最多保留 3,000 個 ID，實際得到 **2,725 個**。PAD=0、BOS=1、EOS=2、UNK=3。每句最多取 35 個詞，另接 EOS。Greedy 最多生成 36 步，遇 EOS 結束文字輸出。

每支 train 影片的字幕先以固定亂數排列，再逐輪循環。單支最多 37 句，所以 40 epochs 已經看過全部 21,735 條 training 字幕。

## 模型怎麼走

紅色 LSTM 與綠色 LSTM 是兩個不同模組，各自沿用編碼與解碼期間的參數。

1. 每個 4096 維影片特徵先投影到 128 維。
2. 編碼時，紅色 LSTM 吃影片投影；綠色 LSTM 吃「紅色輸出＋零詞向量」。
3. 解碼時，紅色 LSTM 繼續走，但輸入改成零向量；綠色 LSTM 吃「紅色輸出＋上一詞 embedding」。
4. Attention 版保留綠色 LSTM 的 80 個編碼輸出。Decoder hidden 與每個位置做 Luong general score，再對 80 個分數 softmax，取 context。
5. Context 與 decoder hidden 串接後做線性層、tanh，再預測詞表。這份實作沒有 input feeding，也沒有 dot-product 的 sqrt(d) 縮放。

完整設定：hidden=128、embedding=128、dropout=0.1、Adam learning rate 0.001、batch size 16、gradient clip 5、CPU 2 threads、seed 20171028。S2VT 為 1,554,469 個參數，attention 版為 1,603,621 個參數。每個 epoch 有 82 次 optimizer updates。

原助教投影片列 200 epochs、hidden 256、Adam 0.001、詞表 3,000，以及 72 分鐘；本包的實際設定與耗時記在每組 training.json。

## 分數先看哪些東西

2017/11/12 的更新版 evaluator，先對多條 reference 取每個詞的最大 count，再用長度最接近候選句的 reference 算 BP。長度差平手時，這支程式保留清單中較早的 reference。本包的 Old 使用同一份 11/12 程式的逐 reference 分支，先各算一個 BLEU-1，再平均；兩個分支都去掉 reference 末尾句點，最後再按影片平均。

本包實際的 100 支 test 有這組結果：

| 40 epochs 選模 | test 新版 BLEU-1 | test 舊版 BLEU-1 | 不同預測句子 |
|---|---:|---:|---:|
| S2VT，按 development 新版選 epoch 1 | 0.695982 | 0.229027 | 1 |
| Attention，按 development 新版選 epoch 38 | 0.615230 | 0.283336 | 36 |

第一組對 100 支影片都說 **a man is a**。把 100 支影片全部配錯，它的輸出與分數完全不動。第二組有 94 支改變句子，新版分數從 0.615230 降到 0.501284，舊版從 0.283336 降到 0.239510。

倒米影片的 16 條 references 更能看清楚評分：a 的最大 count 是 2，man 與 is 各 1，候選句四個詞都被算中；最接近的 reference 也恰好四詞，所以 BP=1，得到新版 BLEU-1=1。Notebook 列出所有 reference、每個 count 與 BP 選到的句子。

閱讀 200 epochs 時，一起看：

- results/comparison.json：六個 checkpoint 的同批 test 比較，保留依 development 舊／新版選出的 epoch。
- results/analysis-200epoch.json：正常影片與全部配錯影片的逐支句子。
- figures/01-training-and-selection.png：訓練 loss 與兩個 development 指標的變化。
- figures/05-attention-over-video.png：鋼琴、狗與球、倒米三支影片每個生成詞對 80 個位置的權重。

## 幾個很快能自己改的地方

**Attention 手算。** 在 Notebook 呼叫 attention_toy(scores=..., values=...)。預設 weights 為 1/6、1/3、1/2，context=(5/3,7/6)，loss=2.069444444。對三個 score 的梯度約為 −0.412037、−0.601852、+1.013889，總和接近 0。

**Teacher 輸入。** 同一個 epoch 38 attention 模型、同一批 8 支影片、dropout 關閉時，teacher probability 1、0.5、0 的 token CE 分別為 2.817401、4.407609、5.091338。scheduled_trace 會列出每一步實際餵入的 ID、真實答案與參數梯度。模型預測的 argmax 被 detach，遞迴 hidden state 保持連續計算。

**一次實際更新。** 開 dropout、teacher probability 0.5，以 Adam 0.001 更新一次，loss=4.299816，更新前 gradient norm=1.640869。這批小於 clip 門檻 5，梯度不會被縮小；影片投影權重最大改變約 0.001。Notebook 使用記憶體中的模型副本。

**Beam search。** beam_toy(1) 留下 A→X→EOS，機率 0.3；beam_toy(2) 保留 B，最後選 B→X→EOS，機率 0.36。真實影片的 compare.py 另外比較 greedy、beam 3，以及 length_alpha=0.7。評分是 log probability / generated_length**alpha，生成長度含 EOS。

## 完整重訓

使用完整的 [2018 HW2-1 資料](https://drive.google.com/file/d/1RevHMfXZ1zYjUm4fPU1CfFKAjyMJjdgJ/view)，解壓後把路徑填到 --data-root。以下命令在配套資料夾執行：

    python prepare.py --data-root "D:/data/MLDS_hw2_1_data"
    python train.py --data-root "D:/data/MLDS_hw2_1_data" --epochs 200 --selection old --output results/retrain-plain
    python train.py --data-root "D:/data/MLDS_hw2_1_data" --epochs 200 --selection old --attention --output results/retrain-attention

預設 teacher probability 全程為 1。另一組實驗可加 --teacher-final 0.5，讓它從 1 線性降到 0.5，並選另一個 output 位置保存。比較時固定 seed、切分、epochs、選模指標與解碼方式。

每輪保存 development 新／舊版各自最佳模型，以及指定 selection 的 best.pt；分數平手保留較早的一輪。200 epochs 共做 16,400 次 optimizer updates。最後以選定模型輸出 train、dev、test 的每支 caption、分數與 aggregate 結果。

重新跑附帶權重的測試分析：

    python analysis.py --data-root example_data --models s2vt s2vt-attention s2vt-200-old s2vt-attention-200-old --output notebook-output/all-model-analysis.json
    python compare.py --data-root example_data --output notebook-output/model-comparison.json

## 原教材

- [2017 Fall A2 課頁](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A2.html)
- [原作業 PDF，53 頁](sources/official-2017-a2.pdf)與 [PPTX](sources/official-2017-a2.pptx)
- [S2VT 原論文](sources/s2vt-2015.pdf)
- [Luong attention 原論文](sources/luong-attention-2015.pdf)
- [Scheduled Sampling 原論文](sources/scheduled-sampling-2015.pdf)
- [BLEU 原論文](sources/bleu-2002.pdf)
- [保留的官方 2017 evaluator](sources/official-2017-bleu.py)

原作業課務保留原年份：11/12 更新評分、11/16 更新三參數介面、11/19 23:59（GMT+8）截止。更新投影片的配分是 baseline 4%、peer 4%、special 2%、review 2%、report 6%，合計 18%；Bonus 另按投影片規定處理。完整講義將原課頁殘留的舊文字與更新投影片對照列出。

## 已完成的200輪結果

兩組在相同150支development上按Old選模，再以greedy評估100支test。

| 模型 | 選中epoch | test New | test Old | 不同句數 | 訓練分鐘 |
|---|---:|---:|---:|---:|---:|
| S2VT | 118 | 0.616982 | 0.278377 | 74 | 183.12 |
| Attention | 139 | 0.599480 | 0.280504 | 83 | 193.41 |

Plain改由New選模會回到epoch 1；attention則選epoch 188。完整六組比較在results/comparison.json。將每個ID換成另一支影片的feature，兩組Old降到0.227415與0.222955，改變100與99句。

固定attention epoch 139，greedy、beam3 alpha0、beam3 alpha0.7的Old依序是0.280504、0.273216、0.284698，平均詞數6.52、5.78、6.34。解碼比較的全部逐片句子也保存在comparison.json。

三支固定例子保留實際錯誤：鋼琴片說成講電話、狗追球說成車在路上、倒米片的描述只提倒水、漏掉米。最後一例New仍為1，因為reference中含water，multi-reference clipping容許該詞命中。原影格、參考字幕與逐詞計算一起放在Notebook。

整份Notebook已從頭執行：21個code cells成功、0個error、11張PNG；六個checkpoint逐片對照官方兩版分數共1200次。已執行版本在notebook-output/mlds2017-fall-a2-follow-along-executed.ipynb。
