# 2017 HW4 聊天機器人：完整跟做包

先用已訓練權重回答幾句話，再打開 follow-along.ipynb 看每一步。筆記本已執行完成，保留資料、梯度、MIXER、rollout、固定回答／換題對照、真實單步更新、test 重算與輸出結果。

## 開始

在本資料夾開啟終端機，使用 Python 3.12：

    python -m pip install -r requirements.txt
    python generate.py BEST sample_input.txt sample_output_BEST.txt
    python mechanics.py

sample_input.txt 一行一句。generate.py 會寫出相同行數的回覆；模式可換成 S2S、RL、BEST。BEST 依 dev BLEU-2 選定，本次是 RL step 275。

Windows 可以直接使用上面的 Python 指令。有 Bash 的環境也可以：

    bash run.sh S2S sample_input.txt sample_output_S2S.txt
    bash run.sh RL sample_input.txt sample_output_RL.txt
    bash run.sh BEST sample_input.txt sample_output_BEST.txt

## 筆記本

用 VS Code 的 Jupyter 功能或 JupyterLab 開啟 follow-along.ipynb，選擇已安裝 requirements.txt 的 Python 環境。它包含 20 個程式格，依序讀資料、做一次 supervised backward、比較 scheduled sampling、算 reward、枚舉 policy gradient 與 baseline、算 TD / reward shaping、實做四個 MIXER 設定、做 prefix rollout、讀訓練曲線、重算兩個模型各 128 題 test，最後實際跑三種推論模式。

也可以直接重新產生並執行筆記本：

    python materials.py

materials.py 使用目前的 Python 啟動 notebook kernel，會更新 figures、follow-along.ipynb 與 outputs/notebook-*.json。完整 S2S/RL 訓練的既有紀錄另存於 outputs。

## 重跑完整訓練

    python train.py --epochs 30 --rl-steps 300 --output rerun

這會從隨機初始化開始訓練 S2S，以 dev BLEU-2 選 supervised checkpoint，再從它訓練 RL。新結果存入 rerun，方便與隨附 outputs 比較。

本次實跑使用 Python 3.12.14、PyTorch 2.15.0+cpu、2 個 CPU threads，訓練與當時評估合計 148.844 秒。硬體與套件版本會影響耗時；套件版本記在 environment-tested.json。資料選取 seed 是 20170519，RL 重新設定 torch seed 為 20170608。

## 資料怎麼來

data/data.json 已含這次選定的 4,352 組對話：train 4,096、dev 128、test 128。每筆保留 movie ID、input / reply line ID、原文與 tokens。

來源是 Cornell Movie-Dialogs Corpus：
https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html

下載、解壓完整原始資料：

    python download_data.py

重新產生資料切分與訓練字典：

    python prepare.py

程式先按 movie ID 切分，再抽出相鄰句對。預處理會移除 HTML、轉 ASCII 小寫、擷取英文詞／數字／標點，保留兩邊各 2–12 tokens 的句對，再以 train 建 2,004 詞字典（含四個特殊詞）。data/CORNELL-README.txt 保留官方資料說明。

官方 README 的 220,579 conversational exchanges 與本程式逐一串接出的 221,616 adjacent pairs 在本文件分別保留；本次解析得到 304,713 行台詞，長度等篩選後有 94,902 個候選句對。

## 模型與 reward

模型是 embedding 96、hidden 128 的 GRU encoder–decoder，加 dot-product attention，共 880,980 個參數。

S2S：30 epochs，batch 64，Adam learning rate 0.001，gradient clipping 5。

RL：從 dev 選定的 S2S 開始，300 steps，batch 16，Adam learning rate 0.0002，loss = REINFORCE + 0.2 × cross entropy。Reward 是逐句 BLEU-2，unigram / bigram clipped precision 各用 add-one 平滑，再乘 brevity penalty。Baseline 是當前模型 greedy 回答的同種 reward；advantage 在反傳時 detach。

這份完整訓練跑的是上述 S2S + RL；scheduled sampling、MIXER、Monte Carlo rollout 用筆記本中的真實小批次操作示範。Actor–critic 的期望、TD target、target network 與 shaping 另有精確數值例子。

## 實測怎麼讀

選模使用 dev；下面列出四份 checkpoint 的 test 評估：

| Checkpoint | Test BLEU-2 | Perplexity | 不同回覆 | 最常見回覆次數 |
| --- | ---: | ---: | ---: | ---: |
| S2S epoch 4，dev 選定 | 0.208843 | 39.1731 | 4 | 106 / 128 |
| RL step 275，dev 選定 | 0.210193 | 39.8249 | 3 | 119 / 128 |
| S2S epoch 30，訓練尾端 | 0.175280 | 73.7067 | 91 | 9 / 128 |
| RL step 300，訓練尾端 | 0.212151 | 39.6212 | 3 | 122 / 128 |

BLEU 小幅增加時，回覆也更集中。直接讀 outputs/results.json 的逐題 input、reference、hypothesis，再配合 figures 裡的曲線看。想做因果比較，下一個實驗從相同 S2S checkpoint 加一組相同步數的 XE continuation。

## 檔案入口

| 檔案 | 工作 |
| --- | --- |
| prepare.py | 原資料解析、movie split、tokenizer、字典 |
| core.py | Seq2Seq、attention、BLEU-2、評估 |
| train.py | 完整 supervised 與 RL 訓練 |
| advanced.py | scheduled sampling、MIXER、prefix rollout |
| mechanics.py | policy-gradient / baseline / TD 精算 |
| generate.py、run.sh | S2S / RL / BEST 逐行推論 |
| materials.py | 圖表、完整執行筆記本 |
| follow-along.ipynb | 已執行的跟做筆記本 |
| outputs/*.pt | 四份權重 |
| outputs/*.json | 逐輪、逐題與數值實驗紀錄 |
| figures/ | 十五張 PNG；其中六張另附 SVG |
| report-example.md | 依本次結果寫好的報告範例 |
| report-template.md | 自己做比較時可填寫的欄位 |

## 原 2017 作業規則

原作業指定 Python / TensorFlow r1.0；本跟做包使用 PyTorch CPU，讓目前環境可以直接執行。

原 run.sh 收三個參數：模式 S2S / RL / BEST、輸入檔、輸出檔；每行輸入對應一行輸出，執行期限為 10 分鐘。原報告最多四頁，包含環境、模型與 reward、效能改善、實驗設定與觀察、分工。原學期截止時間為 2017-06-08 23:59:59 UTC+8。

官方投影片：
https://docs.google.com/presentation/d/1e-9a7MmHDi1OfXrSFh_NOuyXjK2cN640JcZ5D08MBEk/edit

官方課表：
https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS17.html

程式、數值與報告中的「本次」均指這份學習實驗。原教材的 MIXER、actor–critic 與對話 reward 另在完整講義逐步推導。

## 固定回答與換題的實測補充

所有 128 題固定回 i don't know.，以同一個 BLEU-2 算得 0.213536，比 selected S2S 的 0.208843 與 selected RL 的 0.210193 都高。輸入循環位移 31 格、reference 不變時，RL 有 110 / 128 筆回答完全相同；S2S 第 4 輪為 88 / 128，第 30 輪為 2 / 128。完整逐題結果在 outputs/input-controls.json，重算命令為 python analyze.py。

Notebook 最後還會新載入 S2S，對 train 前 16 題做一次真實 policy-gradient 更新，列出 sampled / greedy 回覆、reward、梯度與參數改變量，紀錄在 outputs/notebook-one-step.json。

MIXER 的 s=1 依原論文第 8 頁 Figure 4 / Algorithm 1 保留第一個實際預測位置的 XENT；第 7 頁文字描述逐步到整句 REINFORCE，跟做把 s=0 另外列為全句 RL 延伸。

完整講義逐頁對讀 [Vinyals 2015 v3](https://arxiv.org/abs/1506.05869v3)、[Li 2016 v3](https://arxiv.org/abs/1606.01541v3)、[MIXER v7](https://arxiv.org/abs/1511.06732v7)、[Actor-Critic v3](https://arxiv.org/abs/1607.07086v3)。

原 MIXER Figure 4 在第一個有 XENT 的位置也抽下一個輸入；advanced.py 的 teacher_steps 示範採固定前 s 個正確 target token 再抽後綴的固定前綴變體，逐格顯示各區 loss。
