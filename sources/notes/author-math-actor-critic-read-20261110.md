# Actor-Critic：來源閱讀與圖文覆核

日期：2026-11-10  
作者：math_lessons  
講義：actor-critic  
來源：2021 英文強化學習第3片 Cf-WkM-Xef0。

## 全片與課程脈絡

公開 en-US 字幕共836段，已分1–280、281–560、561–836全文讀完。範圍00:00–31:13.53；媒體實長1873.502041秒，最後字幕與結尾重疊約0.028秒。結尾問答也包含在閱讀中。

來源副本 sources/notes/author-math-rl-captions-Cf-WkM-Xef0.txt，原始字幕 sources/transcripts/Cf-WkM-Xef0.en-US.json。共用 drl_v5.pdf 的64頁已全文讀完；本篇主線為36–46頁，銜接前兩片已完成的 reinforcement-basics。

全片內容依機制收進正文：策略依賴的狀態價值、MC回歸、TD一步關係、八局資料的MC／TD、Version3.5 baseline、可能未來的策略加權、Version4 TD advantage、共享網路、DQN/Rainbow延伸。結尾「A是否一定到B」及「V是單一路徑或多種可能」的問答，分別放入state-history與advantage。

## 八局資料與新增推導

原課資料：第一局A→B拿0、B→終點拿0；接下來六局B→終點拿1；最後一局B→終點拿0。八局共有九次狀態造訪。

正文分別實算：
- MC平方回歸：(0,0.75)。
- 固定批次TD平衡：(0.75,0.75)。
- 初值零、α=0.5、照原順序只做一遍online TD：(0,0.4921875)。
- 把B分成after-A與episode-start的歷史模型，條件回報為0與6/7；合併平均仍是3/4。

原片TD投影片明寫忽略expectation，正文還原Bellman期望式與一筆樣本的target。原圖兩份網路共享參數，正文再分別計算停止bootstrap梯度與兩端共同微分：φ=1時梯度−1.8與+1.44。實跑採semi-gradient與detached actor advantage。

兩步遊戲沿前篇明定環境；其他數字例為作者構造，包含兩狀態持續Bellman過程、精確MC/TD梯度變異數、估值誤差、n-step、終局／截斷、共享線性網路與張量broadcasting。

## 原片影像

用既有 scripts/extract_keyframes.py 與獨占wrapper .qa/extract-math-actor-frames.py 抽24張候選。三張contact sheets已全部實際檢視；採用15張，每張另以完整1280×960輸出顯示並核對圖說：

148、305、395、505、601、684、742、874、940、1138、1348、1455、1510、1574、1628秒。

原片960×720；輸出1280×960為放大輸出，逐圖紀錄upsampled=true。採圖包含完整V定義、敵人數量與策略依賴、MC標籤、回報尾巴、TD兩分支、八局資料分階段標記、Version3.5/4與共享頭。片尾問答停在同一張outline；正文依字幕保留問答，沒有再放三張重複標題頁。

候選取捨、採用區段、SHA與尺寸：sources/notes/author-math-actor-critic-frame-review-20261110.json。

三張實算SVG及PNG均已逐張實際檢視：eight-episode-values、learned-actor-and-critic、mc-td-actor-variance。第一張顯示前50輪同步批次更新，完整數值保留到200輪；第二張是實際600次Actor-Critic更新；第三張使用明定精確Critic的三路徑枚舉。

## 補充第一手來源

- A3C 1602.01783v2：PDF第1–4頁與第14頁Algorithm S3已讀。核對n-step bootstrap、episode終點／收集片段、Actor與Critic更新、共享非輸出層及entropy項。本文實跑是同步、一步、小型Actor-Critic；原文A3C的非同步架構另依其描述定位。
- Rainbow 1710.02298v1：第1–2頁已讀。原片採Figure1，顯示57款Atari遊戲的human-normalized score中位數。原文列六項DQN擴充；圖例上的比較演算法與組合內容各自說清楚。
- Gymnasium Handling Time Limits：完整教學頁的termination、truncation、bootstrap與解法已讀。任務內時間限制加入狀態；外部收集上限保留最後觀察的bootstrap。
- 課堂八局圖已標Sutton v2 Example6.4。另嘗試取得可用原書副本時，Stanford憑證鏈與Berkeley DNS皆失敗，因此未宣告原書全文閱讀；八局資料直接依完整講課、投影片與原幀核對。

補充資料與來源本體記錄在 author-math-actor-primary-acquisition.json 與 author-math-actor-critic-acquisition.json。

## 實際數值與程式

experiments/math_actor_critic_examples.py：382行，SHA0dc2c00dfdfc7d6094fc26e69f76c2a7f6899242859daa6f32e835c24f63ce5f。CPU兩threads、float64、PyTorch2.15.0+cpu，process a99570ce75124b02b2d1ec7ec1f1037d 已exit0並drain至cursor353。

results.json共1784行已全文讀完，SHA80bbf4557313f69ea546ef95a2e06bb37146d1a0ba97e46adc3ba1ced2953796。19組49checks全過，16個訓練checkpoint逐項核對。

固定p=.4,q=.6的第一logit梯度：
- MC與精確TD的平均都是.48。
- 變異數由.9024變成.0384。
- 下一狀態估值誤差−3，使TD平均變成−.24；固定目前狀態baseline的誤差在期望score中消去。
- shared-trunk梯度用手算、autograd及固定數值advantage的中心差分核對。

實際Actor-Critic收600×64=38400局，74457筆轉移。最終p=.994505570452324、q=.9951448471183947，精確J=4.953879898878525；Critic估值4.958539829572541與4.963334905381183。初值、seed731、Actor學習率.08與Critic.1、每局分母及gamma1都寫入正文。

## 呈現與獨立執行

28節16題，15原幀加3實算圖。四段正文Python各自執行通過：
1. batch TD/MC得到[.75,.75]及[0,.75]。
2. semi/full梯度−1.8及+1.44。
3. shared-gradient矩陣與手算一致。
4. 一次Actor-Critic更新得到loss梯度(−.52,−.4)/(−.2,−1)，新機率(.4125423944,.6095604834)，新V=(1.82,3.1)。

226個公式已實際KaTeX渲染、HTML數學保留、60個HTML參照存在性與16題答案位置檢查全部通過。報告 sources/notes/author-math-actor-critic-render-check.json；執行process3bd6afdc66f64000bbda0f7523656d9e exit0/drained816。

## 同儕覆核

Root已獨立讀完382行程式、19群結果／49checks、全部16個checkpoint，並實看三張實算圖，數值通過。28節16題全文及原幀抽查正在進行；正式化時併入最後peer紀錄。


## 最終交付與獨立覆核

Root 已全文覆核 28 節與 16 題、382 行程式、19 組結果與 49 項核對、完整 16 個訓練 checkpoint，另實看 6 張原幀與 3 張實算圖；A3C §4／Algorithm S3、Rainbow 前兩頁及 Gymnasium 時間邊界均已核對。最終紀錄：sources/notes/root-actor-critic-peer-20261110.md，SHA cb6fc1cb4a2c659eefa9f9ac539ed83bb812762e022ea6138b1939c8b9a15901。全文沒有待修項。

正式 content/lessons/actor-critic.json 的唯一變動為 status: draft → ready，正文／圖片／題目與已通過草稿相同。正式 SHA：c2bb123b5d653519fe1a177d21fa1b2dfc6b1847864dbf945eaf032e8970f643。4 段 Python 均已執行、226 式 KaTeX 與 60 項引用通過；未重跑已通過的主實驗。主實算 process a99570ce75124b02b2d1ec7ec1f1037d，exit 0，輸出讀至 cursor 353；snippet/render process 3bd6afdc66f64000bbda0f7523656d9e，exit 0，cursor 816。
