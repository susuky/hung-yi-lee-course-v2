# PPO 2018 獨立互審

審稿：final_links_images。結論：已修正圖說與跟做程式的連動問題，可交 root 合併與 UI 驗收。

## 交付範圍

- 獨立講義：`sources/notes/20261114-fourth-ppo2018.lesson.json`，37 節、44 題。
- Notebook：`notebooks/20261114-ppo2018.ipynb`，15 個 code cells 已重新依序執行，0 errors、5 個內嵌圖。
- 同內容程式：`experiments/ppo_2018.py`。
- 結果：`experiments/output/ppo-2018/results.json`。
- 執行紀錄：`experiments/output/ppo-2018/notebook-execution.json`。
- 既有 Notebook helper：`.qa/20261114-fourth-ppo2018-notebook.py`，修改後沿用原 helper 產生與執行。

## 來源與圖文

全文讀完講義 37 節及 44 題，對讀 645 段 creator 繁中字幕、4 段 range ASR 的 73 個 cues、官方 PPO(v3) 全 29 頁文字。另讀 PPO 論文 1707.06347v2 第 1–7 頁，核對公式 (3)–(8)、Algorithm 1、Table 1、Figure 3；對讀 OpenAI Spinning Up 的 Quick Facts、Key Equations 與 Pseudocode。

逐張原尺寸看完正文全部 38 張圖：32 張 640×480 原片幀、官方 PDF 第 25 頁、5 張重新執行後的數值圖。原片的負 advantage 紅線確實是倍率因子 max(ρ,1−ε)，正文乘上負 A，實算圖的目標因而向右下降。稀有樣本、KL constraint、PPO 更新順序及七個 MuJoCo 任務的圖說與來源對應。

已修正三處圖說：

1. `minimum-keeps-bad-moves` 改為「兩個分支各自乘上 advantage，再取 min」。乘負 A 時，這個先後會改變結果。
2. `from-trajectory-to-step` 的 19:10 原幀仍是 state/action 聯合機率比；alt 與圖說改成先修正聯合分布、再拆出狀態與條件動作兩項，移除不存在的左右分解指示。
3. `surrogate-from-gradient` 改為解釋 p∇log p 如何合成 ∇p，移除原幀尚未出現的「黃色框」說法。

`two-outcomes` 另把「起伏差兩百多倍」寫明為「單筆變異數差兩百多倍」，讓倍數精確對應表格的 variance。

## 核算結果

用獨立的離散求和、解析 softmax 梯度、中心有限差分與 sigmoid 導數重算，與作者結果一致。

| 檢查項 | 重算結果 |
|---|---|
| q=(0.01,0.99) 的重要性取樣 | 均值 −0.8；單筆變異數 80.3701010101；20 筆全無稀有事件機率 0.8179069376 |
| 舊策略 (0.5,0.5)，新策略 (0.8,0.2) | 真回報 0.16；L=0；真改善 −0.09；完整軌跡加權也是 0.16 |
| 同一兩步遊戲改成 (0.6,0.6) | 真回報 0.36；真改善 0.11；L=0.10；差額 0.01 |
| 額外獨立核算 (0.8,0.25) | 真回報 0.20；L=0.025；真改善 −0.05，確認 surrogate 上升也可能伴隨真回報下降 |
| 狀態平均 KL | 0.8×KL((.5,.5)∥(.6,.4)) + 0.2×KL((.8,.2)∥(.5,.5)) = 0.0548777492 |
| ε=.2、A=−2、ρ=.5 | min(−1,−1.6)=−1.6；對 ρ 斜率 0 |
| ε=.2、A=−2、ρ=1.5 | min(−3,−2.4)=−3；對 ρ 斜率 −2 |
| 共享 softmax | 平均目標梯度 (.3,−.7,.4)；更新後機率 (.33242189,.20162407,.46595404)；第一筆倍率 1.6621094645 |
| 正確保存 old logp | ratio 1.1973753202；logit 梯度 .4805214915 |
| 同一即時 graph 作分子分母 | ratio 1；梯度 0 |
| 每次重算目前 logp 再 detach | ratio 1；梯度 .4013123399，會重設累積倍率參考點 |

每局相加與每決策步平均的 1.5 倍換算正確。原始策略梯度、固定 old advantage 與固定 old 狀態分布的先後，能接到 L 的局部近似；clipped objective 的下界敘述明確指向未截斷 surrogate。TRPO 邊界、adaptive β、KL 方向與原論文一致。

44 題逐題核對選項與題解，未改題目；正負 advantage、兩步 surrogate、old logp 三種寫法與 5,120 局／320 次更新的換算均正確。

## 跟做程式修正與真實執行

原 Notebook 在新策略 `pq` 之外仍寫死了 .8/.2 的軌跡機率、結果欄位與圖上黃點。現在全部由 `p_new,q_new` 推導；只改 `pq` 就會連動。原本 minibatch 順序只有 4 個 epochs，正文明確邀請改成 8 時會越界；現在以 `epoch_settings=(1,4)` 指定兩組實驗，按 `max(epoch_settings)` 準備順序。圖標題的更新次數也跟著實際 `len(inner)` 變動。

在原 `.qa/torch-env`（Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu、float64）重新執行全部 15 個 cells，完成於 2026-11-13 22:31:11.995197 UTC，exit 0。Notebook、同內容程式、JSON 與 5 張圖已同步。

預設兩組結果維持：

| epochs | 互動局數 | 更新次數 | 最後精確平均回報 |
|---|---:|---:|---:|
| 1 | 5,120 | 80 | 0.8321491647 |
| 4 | 5,120 | 320 | 0.9637903007 |

另在記憶體執行兩個正文邀請的修改：`pq=(.6,.6)` 的 new metadata、造訪機率、三條軌跡 (.4,.24,.36) 與加權回報 .36 都正確；`epoch_settings=(1,8)` 完成 640 次更新，首批 32 次更新，精確平均回報 .9805111959。交付檔保留原本 1／4 epochs 的預設結果。

## 交接檢查

正文的 42 個本地檔案連結全部存在，38 張圖的 width/height 與實際尺寸一致，首張圖 eager，程式區塊可用鍵盤聚焦。10 張表格保留 caption／thead／th scope 與可聚焦的捲動容器。KaTeX：正文 288 式、題目 21 式，共 309 式，0 errors。

主代理接續正式 content/catalog 合併與桌機／手機 UI 驗收。本次未寫正式 content、catalog、共用 app/CSS，未啟動 browser 或 build。
