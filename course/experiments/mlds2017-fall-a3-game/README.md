# 2017 秋季 A3：Game Playing 跟做包

兩份 Notebook 都附已執行的文字、圖片與權重。從這個資料夾開始：

```sh
python -m pip install -r requirements.txt
python run_fresh_notebook.py
python run_notebook.py
```

`fresh-training.ipynb` 是從零訓練主例，共 17 個 code cells：
60 局 Pong、四個 learning rate 的 Breakout，以及每一步如何接到參數更新。
`follow-along.ipynb` 共 14 個 code cells，直接載入原 2017 wrapper／test()，
比較另外四種探索速度，並拆解生命段、terminal、target 與 replay。

兩個入口都把實際輸出寫回對應 Notebook。也可以用已裝好相同套件的 Jupyter 開檔 Run All。
Notebook 讀取保存的長訓練曲線，重算數值例子與真實更新，再重新執行固定權重評估。

## 從零訓練主例

```sh
python test.py --test_pg --test_dqn
python test.py --test_dqn --dqn_model outputs/dqn-lr-3e-5.pt
python train.py pg --label pg-new --episodes 60 --lr 0.0001
python train.py dqn --label dqn-new --steps 16000 --lr 0.0003
python fresh_step.py
```

新的 label 讓本次訓練另存一份。四組 learning rate 為 3e-5、3e-4、3e-3、3e-2；
其餘設定相同，seed=20171127，每組16,000次決策、3,873次更新、32次target copy。

| 模型 | 訓練預算 | 最後30段訓練平均 | 固定權重測試平均 |
|---|---:|---:|---:|
| PG | 60局／75,024次決策 | −20.166667 | −20.366667（30局） |
| DQN lr=0.00003 | 16,000次決策 | 0.133333 | 0.72（100生命段） |
| DQN lr=0.0003 | 16,000次決策 | 0.533333 | 0.34 |
| DQN lr=0.003 | 16,000次決策 | 0.433333 | 0.48 |
| DQN lr=0.03 | 16,000次決策 | 0.166667 | 0.33 |

相同評估設定的隨機策略：Pong −20.2，Breakout 0.44。
PG主例為完整畫面灰階、80×80 INTER_AREA、/255、相鄰幀差分、首幀=current，
6400→128→6 logits，共820,102參數；RMSprop lr=0.0001、gamma=0.99、gradient norm clip=10。
原2017 helper用SciPy bilinear縮圖、輸出沒有/255；兩者的數值尺度與插值設定在講義分開描述。

DQN主例為4×84×84 uint8 replay，進QNet才/255；conv channels8/16/32，
共210,108參數；SmoothL1Loss、Adam、gradient norm clip=10，
replay4096、warmup512、batch32、每4決策更新、每500決策copy target。
探索率在10,000步內從1降到0.1，測試epsilon=0.01。

`main.py`、`test.py`、`agent_dir/agent.py` 保留2017原版。
外層 `environment.py` 接現代Gymnasium，兩個派生Agent完成四個方法。
DQN轉接層先提供原介面HWC float，再由Agent還原CHW uint8給QNet。
`envs.py` 的skip wrapper在提早終止時用實際最後兩幀；原碼使用固定buffer。
主例訓練對time-limit truncation繼續bootstrap；原done介面將結束合併。
本次已保存評估沒有time-limit truncation。

## 原 wrapper 對照

```sh
python pg.py --evaluate
python pg.py --train-games 128
python dqn.py --steps 20000 --algorithms dqn ddqn
python study.py --rerun-all
python bonus.py
python protocol.py
```

128局Pong權重來自先前完成的訓練，共175,177次決策。
它使用裁切35:195、2×2平均、/255、首幀為零、兩動作，6400→256→2，
共1,639,170參數。本次用原2017 test()再測30局，平均−20.533333。

四組DQN探索衰減為200／2,000／20,000／200,000步，每組20,000次決策。
100生命段平均依序0.38／0.55／0.20／0.27，逐段結果在outputs/study.json。
20,000步衰減基準重用既有權重，其餘三組新訓練；四組本次都重新跑原2017 test()。
模型conv channels16/32/32，共222,932參數、MSE、
lr=0.00015、gamma=0.99、warmup256、batch32、每4步更新、每1000步copy target，
測試epsilon=0.025。

原wrapper已經把像素除以255。訓練reward先加總最多四個emulator frames再取sign；
測試保留raw reward。測試仍保留EpisodicLifeEnv，所以100 episodes依生命段計數；
本次四組各為20個完整遊戲。

## 圖和資料

- `data/pong-episode.npz`：1289步的隨機策略完整Pong遊戲，用來看畫面、動作與回饋。
- `data/pong-on-policy.npz`：保存的PG自己採樣，1160步、−20分；供真正的同策略更新。
- `data/breakout-transitions.npz`：160筆真實transition。
- `data/raw-reward-before.png`、`raw-reward-after.png`：手寫像素控制器第527步得到raw4、clipped1的前後圖。
- `fresh_step.py`：載入模型副本，重算log probability並做一次PG／DQN更新。
- `figures/`：18張實跑與數學圖。
- `original/`：2017官方10個starter檔。
- `pretrained/`：既有128局PG、20,000步DQN／Double DQN權重與原始紀錄。
- `outputs/`：完整曲線、逐局評估、數值例子和Notebook執行紀錄。
- `provenance.json`：保存權重的出處與原碼版本比較。

`bonus.py` 包含GAE、PPO、natural gradient、dueling、PER、n-step、noisy layer和return分布的數值例子。
`fresh_materials.py` 提供讀取保存紀錄重畫圖的 `figures()`；直接執行該檔還會重新建立Notebook，
因此要保留現有執行輸出時，僅呼叫 `figures()`。

## 原作業的版本

原課頁與影片08:30列Pong>7、Breakout>50；現存PDF第10、11頁列>1、>40。
影片09:00的DQN行也印7，口述則是50。
PDF第13頁規定中文報告最多6頁，第18頁明列兩模型各自10分鐘，下載時間另計。

- https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A3.html
- https://github.com/ADLxMLDS/ADLxMLDS2017/tree/master/hw3
- https://www.youtube.com/watch?v=cenP7UIKyMw

本次執行環境：Python3.12.14、PyTorch2.15.0+cpu、Gymnasium1.4.0、ALE0.12.1。
原課指定的PyTorch0.2.0等版本保留在original/與講義，現代入口使用上面的套件。
