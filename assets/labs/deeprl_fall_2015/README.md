# Deep Reinforcement Learning：推導、研究延伸與實訓

本實驗包對應 2015 秋季「Deep Reinforcement Learning」原課。兩篇講義從 MDP、價值估計與 DQN，接到 Gorila、Double DQN、Dueling、DDPG、蒸餾、多代理 Pong 與 empowerment。包內保留原稿 PDF／PPTX、備註、四支完整示範片，以及逐頁、逐段的來源對照。

## 從哪一本開始

三本 Notebook 各附預設版與自訂版，共六份已執行檔。先開預設版，再用自訂版比較改參數後的結果。

| Notebook | 內容 | 格數／程式格／圖 |
|---|---|---|
| [Foundations](../../../notebooks/20261122-deeprl-fall-2015-foundations.ipynb) | 13 群：Student Markov chain／MRP／MDP、六動作 MDP、MC／TD、prioritized sweeping、SARSA／Q-learning、replay／target／Huber、像素與網路形狀、DQN 全梯度、條件變異數、部分觀測、原始 GridWorld | 36／18／15 |
| [Foundations custom](../../../notebooks/20261122-deeprl-fall-2015-foundations-custom.ipynb) | 改折扣率、DQN 步幅、輸入偏置、Huber 門檻、target 週期、觀測先驗 | 36／18／15 |
| [Research](../../../notebooks/20261122-deeprl-fall-2015-research.ipynb) | 12 群：Double target／偏差、Gorila 時序、actor／critic 全梯度、OU、Dueling、蒸餾、共享分支、Pong reward、兩個 channel capacity 例、variational bound、原論文結果 | 34／17／13 |
| [Research custom](../../../notebooks/20261122-deeprl-fall-2015-research-custom.ipynb) | 改動作估值、延遲更新、actor／critic 步幅、soft target、蒸餾溫度、OU 與探索參數 | 34／17／13 |
| [Training](../../../notebooks/20261122-deeprl-fall-2015-training.ipynb) | 展開 15 組保存實驗，再跑 seed 53 的五組短程實驗 | 32／16／13 |
| [Training custom](../../../notebooks/20261122-deeprl-fall-2015-training-custom.ipynb) | seed 913；Student 1,200 steps、連續控制 60 episodes，並改網路／replay／更新參數 | 32／16／13 |

## 執行環境與六個入口

在解壓後的站點根目錄開啟 PowerShell，使用要執行 Notebook 的 Python 環境：

~~~powershell
python -m pip install -r assets/labs/deeprl_fall_2015/requirements.txt
python -m ipykernel install --user --name python3 --display-name "DeepRL 2015"
~~~

Runner 使用 python3 kernel。下面各行會執行整本，保存新輸出，並寫入執行結果：

~~~powershell
python assets/labs/deeprl_fall_2015/run_notebooks.py foundations
python assets/labs/deeprl_fall_2015/run_notebooks.py foundations --custom
python assets/labs/deeprl_fall_2015/run_notebooks.py research
python assets/labs/deeprl_fall_2015/run_notebooks.py research --custom
python assets/labs/deeprl_fall_2015/run_notebooks.py training
python assets/labs/deeprl_fall_2015/run_notebooks.py training --custom
~~~

依序執行三本預設版可用 run_notebooks.py all；三本自訂版用 run_notebooks.py all --custom。也可以在 Jupyter 中選擇對應 kernel，修改前段設定格後 Run All。

若從其他工作目錄執行，把 runner 路徑換成完整路徑。程式以 runner 所在位置決定站點根目錄；Notebook 內的原稿與程式連結則依包內相對結構讀取。

## 修改固定算例

Foundations 與 Research 的設定格有三個入口：

- SETTINGS：折扣率、各種更新步幅、soft-target 比例、OU 係數、蒸餾溫度等。
- EDITS：用點分路徑修改明列輸入，例如 dqn.weights.b1 或 dqn.X.0.1。
- RUN_NAME：本次輸出資料夾名稱，例如 foundations-my-run。

每次先重算全部 25 群，再展開本冊對應的群。原論文成績表及原碼的固定設定保留來源值；教學小例依當次輸入重新計算。表格顯示 10 位有效數字，CSV 保存 17 位。null、NaN 或空 CSV 欄位依表格定義表示原文未提供的數字、牆格或該模型不適用的欄位。

| 位置 | 內容 |
|---|---|
| data.json | 預設例子的完整輸入 |
| results.json | 講義固定算例的保存結果 |
| runs/RUN_NAME/data.json | 該輪套用 EDITS 後的輸入 |
| runs/RUN_NAME/results.json | 該輪全部群的中間值與結果 |
| runs/RUN_NAME/csv/ | 每個可展開表格的完整數值 |
| runs/RUN_NAME/figures/ | 該輪數值生成的圖與 manifest |

同名 run 會更新其檔案。比較兩次結果時，先換 RUN_NAME，或保留上一輪資料夾。

## Training：15 組保存實驗與自己的新一輪

SAVED_TRAINING=LAB/'training' 讀取以下完整實驗：

| 環境 | 方法與 seeds | 每組訓練 |
|---|---|---|
| Student MDP | Tabular、Online、DQN、Double DQN，各用 17／29／41 | 6,000 environment steps；共 12 組 |
| 連續控制 | DDPG，seeds 17／29／41 | 400 episodes × 25 steps；共 3 組 |

Student 從 Class1 出發，Sleep 為終止狀態。網路為 5 維 one-hot→16 ReLU→2 輸出，完整保存 transition、replay 抽樣索引、每次更新、target 複製時點和 checkpoint。評估直接解該 greedy policy 的線性方程。12 組最後都選出四個最佳動作，起始價值為 4.3；各組 Q 誤差和 Bellman residual 另列。

連續控制使用
\(x_{t+1}=.8x_t+.4a_t\)、
\(r_t=-x_t^2-.2a_t^2\)、
\(a_t\in[-1,1]\)。
狀態包含位置與剩餘時間比例。Actor、critic、兩個 Adam、OU 噪音、replay 和 soft target 的輸入與更新均保存。評估固定從 −.8、−.4、.4、.8 出發，關閉探索噪音，並列零控制與有限時域 Riccati 參考。三組最終平均回報約為 −.570509、−.587443、−.595761，Riccati 參考為 −.560744。

Training 的 RUN_SHORT=True 會依 CONFIG 產生新一輪：

- 預設：seed 53；四種 Student 方法各 800 steps；DDPG 40 episodes × 25 steps。
- 自訂：seed 913；四種 Student 方法各 1,200 steps；DDPG 60 episodes × 20 steps。
- CONFIG['student'] 可改 steps、gamma、learning_rate、hidden、batch_size、replay_capacity、target_period、epsilon_steps。Tabular 的更新率固定 .1。
- CONFIG['continuous'] 可改 episodes、gamma、horizon、hidden、batch_size、replay_capacity、actor_lr、critic_lr、tau、ou_theta、ou_sigma。

OUTPUT_NAME 決定該輪位置；新模型存到 runs/OUTPUT_NAME/short-training/。CSV 與圖放在同一 run 的 csv/、figures/。將 RUN_SHORT=False 後 Run All，會讀取該資料夾已有的短程結果；表格同時列出該結果實際保存的設定。

完整 15 組的資料在 training/。固定算例、完整保存實驗和 Notebook 新短程實驗各有自己的路徑，可以逐批對照。

## 直接呼叫程式

重算固定預設小例並另存：

~~~powershell
python assets/labs/deeprl_fall_2015/deeprl_examples.py --output assets/labs/deeprl_fall_2015/runs/my-fixed-results.json
~~~

重新訓練完整規模並另存到新目錄：

~~~powershell
python assets/labs/deeprl_fall_2015/train_experiments.py --output assets/labs/deeprl_fall_2015/runs/full-my-run --seeds 17 29 41 --student-steps 6000 --continuous-episodes 400 --only all
~~~

只跑 Student 或連續控制，將最後一個參數改成 --only student 或 --only continuous。更細的參數可直接使用 train_student(...)、train_continuous(...)，或修改 Training Notebook 的 CONFIG。

## 原課與圖表怎麼對照

- [原課 PDF](../../../sources/pdf/mlds2015-introduction-to-deep-reinforcement-learning.pdf) 共 30 頁。PPTX 有 31 張，第 8 張為隱藏頁；它的四組問題已接到 Foundations。
- 正式課表日期為 2015/12/18，原封面日期為 2015/12/11；來源索引保留兩個位置。
- 四支完整影片分別是 Breakout、DDPG policies、Enduro saliency、合作 Pong。講義採用原尺寸幀，影片索引列出各段的教學落點。
- Breakout 的 2／12 小時與 500,000／2,500,000 training frames 沿原示範片字幕；Nature 2015 的網路與實驗設定由原論文另列。
- sources/notes/20261122-deeprl-fall-2015-full-reader-page-index.json、同前綴 demo-coverage.json 可追到原頁與原片時間。
- 原論文的表格、修改過的符號和新增教學輸入在正文旁分別標明。算例列出所有輸入，實訓則保留每一步資料與評估軌跡。

程式以 NumPy 實作前傳、反傳、SGD、Adam 和取樣；Notebook 另外使用 pandas、Matplotlib、IPython、nbformat 與 nbclient 展開結果。依賴版本列於同目錄 requirements.txt。
