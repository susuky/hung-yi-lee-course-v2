# 2015 春季 MLDS：三份作業實作

三本 Notebook 從小算例走到資料讀取、模型訓練、選模和作業格式輸出。每本另附一份改過參數且已執行的 custom 版本。

| 作業 | 預設 Notebook | 自訂 Notebook | 本輪工作 |
|---|---|---|---|
| HW1 聲學分類 | [HW1](../../../notebooks/20261122-mlds2015-spring-hw1.ipynb) | [HW1 custom](../../../notebooks/20261122-mlds2015-spring-hw1-custom.ipynb) | 5 組算例、3 個 MLP、逐幀 CSV |
| HW2 結構化聲學 | [HW2](../../../notebooks/20261122-mlds2015-spring-hw2.ipynb) | [HW2 custom](../../../notebooks/20261122-mlds2015-spring-hw2-custom.ipynb) | 7 組算例、感知機與 hinge 訓練、音素字串 CSV |
| HW3 語言模型 | [HW3](../../../notebooks/20261122-mlds2015-spring-hw3.ipynb) | [HW3 custom](../../../notebooks/20261122-mlds2015-spring-hw3-custom.ipynb) | 5 組算例、新 RNN 短訓練、5,200 候選與 112,244 個逐詞分數 |

## 開啟與重跑

在解壓後的根目錄開啟 PowerShell，安裝套件並啟動 JupyterLab：

~~~powershell
python -m pip install -r assets/labs/mlds2015_spring_homework/requirements.txt
python -m jupyterlab
~~~

開啟上表任一 Notebook，修改前段的 CONFIG，再執行 Run All。output_name 決定本輪資料夾；要保留上一輪結果，先換一個名稱。

也可直接執行整本：

~~~powershell
python assets/labs/mlds2015_spring_homework/run_notebooks.py hw1
python assets/labs/mlds2015_spring_homework/run_notebooks.py hw2
python assets/labs/mlds2015_spring_homework/run_notebooks.py hw3
python assets/labs/mlds2015_spring_homework/run_notebooks.py all --custom
~~~

runner 使用目前 Python 的 kernel，執行前會清空該 Notebook 的舊輸出。可從根目錄或 notebooks 目錄開啟；根目錄需保留 assets、sources、notebooks 的相對結構。

## 修改哪些參數

HW1 可改手算步長、輸入尺度、前後文半徑、保留輸入與音素機率。實訓的隨機種子、雜訊、hidden 寬度、context radius、epochs、batch size、learning rate、momentum、L2 都在 CONFIG。

HW2 可改 emission/transition 尺度、hinge 步長、小感知機的步長與輪數。聲學實訓另有資料種子、雜訊、epochs、兩種訓練步長與 L2。

HW3 明列小 RNN 的 31 個初值、input/target IDs、h0、步長，以及 bigram α、class logits、目標詞。新 RNN 可改 hidden、classes、batch size、epochs、learning rate、momentum、clip norm、seed 和句數。surface_alpha 控制尾端詞分配。

## 資料與實驗

HW1、HW2 使用講義建立的 69 維聲學資料：12 位說話者、每人 10 句、8 種實際音素，仍使用完整的 48 類輸出及原作業音素對照。8 位說話者訓練、2 位驗證、2 位測試。每次改 seed 或 noise 後會重新生成該輪資料，再完整訓練。原介面的 ARK、LAB、兩種 map 和輸出格式在各課逐項說明。

HW3 保留公開原資料的 522 本書與 MSR 1,040 題。書籍切為 470 本 train、52 本 validation；基本詞表、unigram/bigram 計數與尾端詞頻都由 train 建立。原 Readme 的 development 為前 520 題、test 為後 520 題。五個候選逐一計分後才讀答案計算正確數。

完整兩輪 RNN 結果在 hw3/training，包含 15,338 次更新、首批全部中間量、最佳第 11,504 步及完整 validation。Notebook 會讀取這份保存結果；當次短訓練則另外產生新模型：

| 版本 | 每輪句數上限 | Epoch | Hidden | Classes | 更新次數 |
|---|---:|---:|---:|---:|---:|
| 預設 | 5,120 | 1 | 32 | 64 | 20 |
| custom | 3,072 | 1 | 24 | 32 | 24 |

兩個版本接著都評估完整 52 本 validation、5,200 候選與 112,244 個 token。保存的兩輪曲線和當次短訓練曲線各有標題與分開的資料入口。執行時間會隨 CPU 與套件版本改變；作者此次兩本 HW3 約為 58 秒與 68 秒。

## 本輪輸出

每本的完整入口是 runs/<output_name>/run_results.json。

| 路徑 | 內容 |
|---|---|
| config.json | 本輪所有設定 |
| math-results.json | 每組手算的輸入、前後向與更新 |
| csv/ | 逐座標表、完整歷程、原表及資料清單 |
| figures/ | 本輪圖片及尺寸、圖說 manifest |
| acoustic/ | HW1/2 的新資料、各模型、checkpoint 與提交檔 |
| language/ | HW3 的新模型、首批 NPZ、history 與 validation |
| evaluation/ | 新模型的 mapped-ID 候選、逐詞分數及答案 |
| surface-evaluation/ | training-only 尾端 q、修正分數與答案 |

小算例的 all-values.csv 逐一列出 JSON 路徑與原值。大型首批陣列保留在 first-update.npz；Notebook 列出全部陣列名稱、形狀，並輸出指定梯度和 token loss CSV。

HW3 token 表中，基本詞的 tail count 在 CSV 留空，Notebook 顯示 NaN，log q 為 0。候選總表的 tail_word_count=0 表示該候選不在尾端詞表。原分數、修正後分數和每個 mixture 權重都分欄保存。

## 接自己的聲學檔案

train_from_files.py 接受 ARK、LAB 與 speaker split。split 格式沿 acoustic/data/speaker-split.json。這個例子訓練目前包內的聲學資料，另存新資料夾：

~~~powershell
python assets/labs/mlds2015_spring_homework/acoustic/train_from_files.py --ark assets/labs/mlds2015_spring_homework/acoustic/data/train.ark --labels assets/labs/mlds2015_spring_homework/acoustic/data/train.lab --split assets/labs/mlds2015_spring_homework/acoustic/data/speaker-split.json --out assets/labs/mlds2015_spring_homework/runs/my-acoustic --method mlp --epochs 30 --hidden 24 --radius 0 --batch-size 128 --learning-rate 0.08 --momentum 0.9 --l2 0.001
~~~

逐幀輸出、5,616 維 joint feature 與音素字串分別使用 acoustic/submission.py 的 frames、features、sequence 子命令；完整參數與範例列在 HW1/HW2 講義。

## 重做完整語料訓練

將 max-training-sentences 設為 0，便會使用該輪全部 train 句子。以下命令另存一份完整實驗：

~~~powershell
python assets/labs/mlds2015_spring_homework/hw3/train_language_model.py --data assets/labs/mlds2015_spring_homework/hw3/data --out assets/labs/mlds2015_spring_homework/runs/my-full-language --epochs 2 --batch-size 256 --hidden 32 --classes 64 --learning-rate 0.15 --momentum 0.9 --clip-norm 5 --seed 2015 --threads 4 --monitor-sentences 8192 --max-training-sentences 0
python assets/labs/mlds2015_spring_homework/hw3/evaluate_choices.py --training assets/labs/mlds2015_spring_homework/runs/my-full-language --out assets/labs/mlds2015_spring_homework/runs/my-full-evaluation
python assets/labs/mlds2015_spring_homework/hw3/lexicalize_scores.py --evaluation assets/labs/mlds2015_spring_homework/runs/my-full-evaluation --out assets/labs/mlds2015_spring_homework/runs/my-full-surface --alpha 0.1
~~~

完整訓練的作者保存時間約 24 分鐘。evaluation 與 surface-evaluation 都輸出 Id,Answer 格式；mixture 權重以 development 正確數選擇，完全同分時選參數表前面的值。

## 原來源

課程日期與共同要求來自 Rule v2、Announcement 3/20 和臺大 NOL。當年的公開實作保留 ARK/LAB、音素表、Part A/Part B 與 MSR 輸出介面。各來源檔、頁碼和版本差異連在講義對應段落。

HW1/HW2 的實驗資料與手算參數由本講義建立；HW3 的 522 本書、1,040 題、原 sample 分數與論文表格另保留原檔及讀取記錄。程式、模型、資料分割與實際輸出都收在同一個資料夾結構內。

HW3 的 5,200 個候選共有 4,867 種完整 token-ID 序列。相同 ID 序列共用一次前向傳遞的逐詞 log probability，再依各候選自己的空格位置加總；完全同分按 a–e 順序選第一個選項。
