# Actor-Critic 2018：來源閱讀與畫面紀錄

## 完成範圍

- 影片：DRL Lecture 6: Actor-Critic，j82QLgfhFiY。
- 原片：sources/video/j82QLgfhFiY.mp4，640×480，2055.267846 秒。
- creator 繁中字幕：sources/transcripts/j82QLgfhFiY.zh-TW.json，704 cues，首段 0 秒、末段 2054.76 秒，全文已讀。
- 唯一超過 4 秒的字幕空檔：865.42–870.36 秒。以既有 scripts/recheck_asr_range.py 在 CPU small/int8 重轉 855–879 秒，7 cues 全讀，保存在 sources/transcripts/rechecks/j82QLgfhFiY-000855-000879.json。空檔內未產生新增 cue；前後字幕與原幀都在同一段 advantage 定義／循環。ASR 的 activity 等音近詞按創作者字幕與投影片標題讀為 Actor-Critic，原始 ASR 保留。
- 官方 AC.pdf 18 頁文字與公式全文已讀；AC.pptx 的 18 張文字、18 份 notes、連結全部已讀。PPTX notes 按 relationship 配頁。
- 全片結尾 2044 秒後詢問有無問題，接著結束；來源沒有另外一段觀眾提問與回答。
- 已完整讀現有 content/lessons/actor-critic.json 的 30 節與 20 題。既有篇已有 MC/TD、估值偏差、n-step、共享骨幹與訓練實作，本篇用短銜接後轉入 entropy、A3C worker、DPG/DDPG，獨立 lesson_id 為 a3c-ddpg-2018。

## 原片全段對照

| 原片範圍（秒） | 讀到的內容 | 本篇去向 |
|---|---|---|
| 0–36 | A3C 名稱與起點 | 兩條梯度路徑 |
| 36–307 | PG review、五種回報 1/−10/2/3/100、條件平均 | five-returns、conditional-q |
| 307–376 | V 與 Q 的意義及輸出接口 | conditional-q、one-value-network |
| 376–510 | Q 取代 G、V 作 baseline、advantage | conditional-q |
| 510–854 | Q=E[r+V(next)]、一步取樣、只估 V | one-value-network |
| 854–951 | 互動→估 V→更新 actor→下一輪 | value-policy-loop |
| 952–1062 | shared image features、policy/value heads | shared-trunk |
| 1064–1120 | entropy regularization 與探索 | entropy-distribution、entropy-numbers |
| 1121–1175 | 鳴人影分身比喻 | shadow-clones |
| 1176–1332 | local copy、收資料、算梯度、中央已更新仍加舊梯度 | copy-local-snapshot 到 worker-clocks |
| 1332–1537 | 以《棋靈王》說明 critic 給方向、連續 action、actor 學 argmax | action-slope、actor-as-solver |
| 1537–1626 | actor→action→Q、固定 Q 參數、梯度上升 | chain-rule 到 freeze-critic |
| 1628–1688 | actor/Q 交替、replay 與探索 | alternating-actor-critic、replay-state-objective |
| 1688–1783 | Q-learning replay/target 迴圈 | keep-dqn-loop |
| 1783–1980 | DDPG 四處改動：選 action、target actor、actor loss、target actor 更新 | ddpg-change-one 到 ddpg-change-four |
| 1981–2042 | GAN/AC 訓練方法相互借鏡 | gan-connection |
| 2044–2054.76 | 邀請提問與結尾 | 全段讀完，無另段 QA |

## 37 張候選原幀：全部原尺寸檢視

20、160、215、290、350、430、490、560、635、770、825、868、900、1025、1105、1160、1220、1248、1280、1318、1360、1438、1465、1530、1580、1605、1660、1695、1760、1808、1858、1904、1934、1965、1976、1995、2038。

使用既有 scripts/extract_keyframes.py。每張 640×480，未裁切原圖。逐張 native 查看，每批最多三張；contact sheet 僅作產物索引，沒有用來替代逐張檢視。

正文採用 21 張：
290、490、635、868、1025、1105、1160、1220、1248、1280、1318、1438、1580、1605、1660、1695、1808、1858、1965、1976、1995。

其餘候選多為同頁、同一公式的雷射筆位置或重複動畫狀態，保留在 sources/frames/j82QLgfhFiY.json 與 assets/frames/j82QLgfhFiY。

## 官方課件與原論文

- sources/pdf/ml2020-ac.pdf：18 頁全文；第 4、11、12 頁另以原尺寸渲染檢視。正文採第 12 頁的 Q(action) 曲線，其他主圖用原片幀。
- sources/slides/mlds2018-ac.pptx：18 張文字／notes 全讀。notes「Add some noise」與原片的探索敘述相符。
- sources/papers/math-actor-a3c-1602.01783v2.pdf：第 3–4、14 頁，含 Algorithm S3 全文。
- sources/papers/sixth-dpg-silver2014.pdf：第 2–5 頁全文，第 5 頁 native。核對 deterministic policy gradient、Jacobian 方向、off-policy 近似、action gradient 的角色。
- sources/papers/sixth-ddpg-1509.02971v5.pdf：第 2–5、11 頁全文，第 5 頁 Algorithm 1 native。使用 2016 v5 對應課程年代。
- sources/papers/sixth-gan-ac-1610.01945v3.pdf：第 2–5 頁全文；論文 ID 已確認為 1610.01945，與 GAIL 的 1606.03476 分開。
- 公開主來源網址與本地 PDF 已列入 lesson.sources；本次取得的原論文 metadata 存同前綴 papers-acquisition.json。

## 記號與內容處理

1. 五個回報是原課例子，五種各 1/5 的機率由跟做本設定，正文已明寫。
2. 原課 TD 與 DDPG 演算法頁省略 gamma／terminal mask。正文把 gamma 與真正終止 d 寫回，數值也一致使用。
3. 原課 Q=一次 r+V(next) 的頁面以「一步樣本」解釋；精確等式放在條件期望上。
4. A3C local rollout 採 sum，半平方 value loss 的尺度另寫清楚。三步紀錄與延遲梯度是指定資料／事件的數值例子，DDPG 才是本篇完整神經網路訓練。
5. DPG on-policy 定理的折扣造訪權重、DDPG replay batch 的固定 critic 目標、off-policy 近似分別說明。
6. 原課每 C 步 hard copy，原論文每步 Polyak update，各自註明來源。手算 tau=0.2，target 曲線 tau=0.1，完整訓練 tau=0.02，各段設定各自列出。
7. 兩筆 replay 的 critic 更新採半 MSE；完整訓練採一般 MSE。共享參數導致第一筆 Q 微幅遠離 target、總 loss 仍下降，圖說／正文／題解均保留這個結果。
8. GAN 表格的黃色依原論文讀為當時尚未展示改善；沒有把歷史方法表轉寫為現今通用規則。

## 實作與圖

- experiments/a3c_ddpg2018.py：百分比儲存格格式。
- notebooks/20261114-a3c-ddpg2018.ipynb：18 個 code cells，全部有 execution_count，8 張圖嵌入，0 error。
- 沿用既有 .qa/20261114-fourth-ppo2018-notebook.py 的逐格執行／stdout／實圖保存段，未建立新通用產生器。
- 最終執行：2026-11-14T00:48:02.539535+00:00 至 00:48:28.370366+00:00，process 30d888c10b9649bf8dae6329d09452e8，exit 0。
- 所有數值：experiments/output/a3c-ddpg-2018/results.json。
- 八張圖 01–08 均原尺寸檢視，沒有裁掉標題、軸標籤或圖例。
- float64 手算：conditional mean／TD、entropy、三步 rollout、stale gradient、DPG analytic/autograd/finite difference、波紋 Q 導數、兩筆完整 DDPG 更新、target tracking。
- float32 CPU 訓練：seed 23，6500 environment steps，6100 次 actor／critic 更新，541 完整局加最後 8 步。
- 固定 41 起點：初始 actor −0.1515727892，最後 −0.0146458868，zero action −0.1521322354，模型參考 −0.0119778522。
- critic value RMSE 0.0063513228；平均 Q−return = −0.0062422070。整條 14 個 checkpoint 評估序列保留。

## 課表對應

- 官方 playlist PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_ 的 position 6 是 j82QLgfhFiY。
- 2019：ml2019-spring-t01-r014 的 optional playlist。
- 2020：ml2020-spring-t01-r019-lecture 的 Advanced Version playlist／slide 3。
- 2018：mlds2018-spring-t06-r004 的 Actor-critic PDF/PPTX 對應本課；來源 HTML 的 View 連結卻和下一列 Sparse Reward 一樣指到 -5cCWhu0OaM。sources/pages/mlds2018-spring.html 已直接核對。
- handoff 要追加本片的課件／playlist 關係，保留原始錯連的證據。-5cCWhu0OaM 的影片工作仍獨立；HW4-2 也由另一作者處理，不把整列由本篇一併標 complete。

## 作者收尾

36 節、40 題、21 原幀＋1 官方 PDF 圖＋8 實算圖，共 30 張。40 個本地引用全部存在，所有圖片宣告尺寸與實際一致，首圖 eager，16 張表均有 caption/thead，兩個 pre 均可鍵盤聚焦。既有 KaTeX helper 檢查 21 個 display blocks，0 error；較長公式已用 aligned 拆行。正式 content、catalog、README、PROJECT_NOTES、app、CSS、build 與 browser 均交由 root 的整合與驗收流程處理。
