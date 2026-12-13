# 從零訓練的 Pong／Breakout 主例

開啟 **fresh-training.ipynb** 可以依序看：實際遊戲輸入、回饋倒算、60 局 Pong 訓練、四個 learning rate 的 DQN、真實策略與 CNN 參數更新、原始 test.py 評估，以及 baseline、PPO 和 distributional projection 的數字例子。

## 安裝與執行

在這個資料夾執行：

~~~sh
python -m pip install -r requirements-fresh.txt
python run_fresh_notebook.py
~~~

執行器會用 Python 3 的 Jupyter kernel 逐格執行並保存輸出。也可以在 Jupyter 開啟 fresh-training.ipynb 後 Run All。保存版本有 35 格，其中 17 格程式已全部執行、9 張圖片。

原碼對照的 follow-along.ipynb 保留 128 局 Pong 權重與四組 20,000-step 探索實驗，執行方式是 python run_notebook.py。兩份 Notebook 的權重與實驗設定如下。

| 設定 | fresh-training.ipynb | follow-along.ipynb |
| --- | --- | --- |
| Pong 訓練 | 60 完整遊戲、75,024 decisions | 已存 128 完整遊戲、175,177 decisions |
| Pong 輸入 | 整張灰階→80×80→/255；首幀=current | crop35:195→2×2平均→/255；已存權重首幀=zero |
| Pong 網路 | 6400→128→6 | 6400→256→2；action IDs 2、3 |
| DQN 比較 | learning rate 3e-5、3e-4、3e-3、3e-2 | epsilon decay 200、2000、20000、200000 |
| DQN 每組預算 | 16,000 decisions | 20,000 decisions |
| DQN channels | 8／16／32 | 16／32／32 |
| DQN loss | Huber、gradient norm clip10 | MSE、未做 gradient clipping |
| DQN test epsilon | 0.01 | 0.025 |
| Atari wrapper | envs.py 的現代介面 | 直接執行 original/atari_wrapper.py |

## 保存的實際結果

Pong 60 局權重在 30 個完整遊戲的平均是 −20.366667，同條件均勻隨機策略是 −20.2。這份權重仍常以接近 −21 分結束。

四個 DQN learning rate 的 100 生命段平均依序為 **0.72、0.34、0.48、0.33**；同條件均勻隨機策略是 0.44。每組各有 80 次生命結束與 20 次真正 game over。原作業 test=True 關掉 reward clipping，保留 EpisodicLife，因此這裡的 episode 單位沿用生命段。

完整 config、逐局／逐段分數、更新次數、執行秒數，都在 outputs/pg-reinforce.json 與 outputs/dqn-lr-*.json。原課頁／影片列 PG>7、DQN>50；現存 PDF 列 PG>1、DQN>40。兩份來源的門檻保留在講義版本表。

## 接回原始評估入口

~~~sh
python test.py --test_pg --test_dqn
python test.py --test_dqn --dqn_model outputs/dqn-lr-3e-5.pt
~~~

預設載入 outputs/pg-reinforce.pt 與 outputs/dqn-lr-3e-4.pt。main.py、test.py、agent_dir/agent.py 沿用原始 2017 starter；environment.py 對接目前的 Gymnasium／ALE。四個方法的角色可在 agent_dir/agent_pg.py 和 agent_dqn.py 查看。

## 開始一個新的訓練設定

為新實驗指定 label，輸出會寫入相對應名稱。

~~~sh
python train.py pg --episodes 300 --lr 0.0001 --label pg-300
python train.py dqn --steps 100000 --lr 0.00003 --label dqn-100k
python train.py dqn --steps 100000 --lr 0.00003 --double --label ddqn-100k
python train.py dqn --steps 100000 --lr 0.00003 --dueling --label dueling-100k
~~~

DQN 的 target_every、warmup、train_every、exploration_steps 都以 agent decisions 計。預設 16,000 decisions、warmup512、每4 decisions更新，共3,873次 optimizer updates；target每500 decisions複製，共32次。

Notebook 的單步 PG 更新使用 data/pong-on-policy.npz。這條軌跡由保存的同一策略抽樣，含1,160 decisions、總分−20，並保存採樣當時的 log probability。更新時重算的最大差約2.38e−7。此處建立新的 optimizer state，展示一次更新的資料流；保存的 checkpoint 維持原值。

## 程式位置

- envs.py：Pong／Breakout 現代環境、灰階與回饋倒算。
- core.py：Policy、QNet、Replay、DQN／Double DQN target。
- train.py：真實訓練與凍結評估。
- fresh_step.py：從保存策略採樣與單步更新。
- capture.py：實際畫面、replay，以及 raw reward4→clipped1 事件。
- fresh_materials.py：依保存數字重畫9圖與產生 Notebook。
- run_fresh_notebook.py：執行並保存 Notebook 輸出。

原始來源：<https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A3.html>、<https://github.com/ADLxMLDS/ADLxMLDS2017/tree/master/hw3>、<https://www.youtube.com/watch?v=cenP7UIKyMw>。
