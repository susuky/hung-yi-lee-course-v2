# 強化學習主篇來源閱讀與圖文覆核

日期：2026-11-10  
作者：math_lessons  
講義：reinforcement-basics  
本批：2021 英文主課前兩片。後三片已取得，另批製作。

## 完整閱讀範圍

- 0oucZNfBXlI：公開 en-US 字幕 1,179 段，分四次讀完 1–300、301–600、601–900、901–1179；00:00–42:07.15。媒體長度 2527.050884 秒。
- jbN0oYLtXps：公開 en-US 字幕 932 段，分三次讀完 1–300、301–600、601–932；00:00–38:47.03。媒體長度 2327.010975 秒。
- 共用 drl_v5.pdf：64 頁全文，包括前三十五頁基礎／策略梯度，後續 Critic、MC／TD、稀疏獎勵與模仿學習。本文後段保留三張 PDF 圖作銜接，後三片影片另行完整製作。
- 原片末尾字幕稍超出媒體約 0.10／0.02 秒，屬時間取整範圍；最後一段與結尾均已讀到。第二片 35 分鐘後為嵌入式動作展示，已讀其前後引介與講評，並檢視 2148、2190、2280 秒的實際場景。

逐段主題對應與精確路徑保存在 author-math-rl-main-source-read-20261110.json。讀稿副本為 sources/notes/author-math-rl-captions-<ID>.txt，原始來源為 sources/transcripts/<ID>.en-US.json。

## 本批補進講義的內容

原有六個 anchors：loop、return、policy、critic、explore、imitation 全部保留。

前兩片的 actor／environment 互動、分類形式的策略輸出、抽樣與剪刀石頭布、episode 回報、黑箱環境、正負交叉熵權重、立即獎勵、return-to-go、折扣、baseline、每輪收集新資料、下游策略改變價值、on/off-policy、PPO 動機與探索皆納入。問答中的「不做某個動作」與明確 stay 動作、argmax 與抽樣、終局獎勵等也保留。

新增兩步遊戲明寫為作者構造。第一步直接領1分或準備得0分；準備後第二步休息0分或射擊5分。它貫穿精確軌跡機率、梯度、短視回報、舊資料分布與真正抽樣訓練。其餘 bandit、兩個獨立動作與共享 baseline 也是明定輸入的新例子。

## 來源核對與細節

1. 英文 Basics 原片的動作順序為 left／right／fire，機率 0.7／0.2／0.1；PDF 第11頁順序不同。本文依採用的原片畫面寫。
2. 原片以 off-policy 標題引入 PPO。另完整讀 PPO 原論文 1707.06347v2 的前五頁、Section 1–5 與 Algorithm 1，核對每輪新採樣、同批資料多輪 minibatch 更新。官方 Spinning Up 的 PPO Quick Facts／Key Equations／Pseudocode 已讀，本文採其 on-policy 分類並交代影片脈絡。
3. Policy gradient 的軌跡機率、log-derivative、return-to-go 與 baseline 推導，另對照 Spinning Up policy-gradient 全文。保存 HTML 與原論文 PDF／文字。
4. 原始 HW12 中文 notebook cell31／35、英文 cell28／32 已直接讀原碼，索引從0起算。原 starter append 即時 reward，旁註 medium 才改折扣 return；五局後以整批 mean／std 處理，loss 是 sum。本站 HW12 改進版先逐局回推 return 再串接，正文有分開標示。
5. 折扣目標定為從整局起點的 J_gamma 時，本文明寫外層 gamma^t 與相對 G_t 的配套；實際訓練固定 gamma=1。
6. baseline=2.2 的零變異數結果明定為純量 bandit，並由 score² 加權公式推導；不是套用到所有狀態價值的數字。
7. PDF 第39頁為講解遞迴而省略 expectation；本文以一筆樣本 TD target 與真正終止旗標書寫。

## 影像取捨

兩片共抽 44 張候選，六張 contact sheets 全部實看。採用 24 張原片幀：Basics 10 張、Policy Gradient 14 張；每張均以完整輸出尺寸單獨顯示、比對文字。另實看 PDF 第37／39／48頁與三張實算圖。

原影片為960×720；沿共用擷取器輸出1280×960，這是放大輸出，逐圖紀錄 upsampled=true。未把 PDF 或自行繪製圖稱作原片幀。候選原因、採捨、原尺寸與 SHA 保存在 author-math-rl-main-frame-review-20261110.json。

取捨以完整機制為準：移動0分／射擊5分前後畫面、完整 sampled-policy 輸出、黑箱軌跡圖、正負 CE、連續評價、各版 return／discount／baseline、更新與舊狀態分布、探索及動作展示。標題頁、動畫尚未完成的公式、重複演算法與片尾品牌頁留在候選紀錄。

## 數值與可執行內容

- experiments/math_reinforcement_examples.py：413 行、18 組、53 checks；CPU2threads／float64，Torch2.15.0+cpu。
- 實跑 SHA：734523c1127c0f477e41c780e914ae15d8f4d2d912dd2b777539aafc794fdcdb。
- results.json：e9b318edbab1beef8b7073d5ea96f7a034634189e50dc282eb3ff395c6445d9f；1,799 行已全文讀完。
- return-to-go 與 immediate 各400次更新×64局、同 seed731。最終精確回報4.929109463776494／1.1391361441230903；準備機率0.9909963348032382／0.0375920276164601。
- 梯度已與閉式、autograd、中心差分相互核對。舊資料 importance ratio、批內 baseline 偏差、entropy、PPO正負A、actor detach 與 TD 手算均有實際結果。
- 三張SVG與PNG均取自這次結果，作者與root均已實看；沒有重跑訓練來調整圖面。
- 正文三段 Python snippet 已獨立執行：weighted CE、逐局 return、兩局的一次 actor 更新。最後一段得到梯度(-1.3,-1)，更新後機率(0.4315659140704817,0.623742789741294)。
- 245 式實際 KaTeX 渲染通過；HTML數學保留、原六anchors、18題答案位置與96個HTML引用的路徑檢查通過。報告 author-math-reinforcement-basics-render-check.json。

## 同儕覆核

Root 已全文讀完31節／18題、413行程式、1,799行結果的18組／53 checks及兩組各22個checkpoint；三張實算圖與六張原幀（Basics1048秒、PG565／725／1246／1905／2059秒）均已實際檢視。另讀 Spinning Up 策略梯度／PPO 與 PPO v2前五頁 Algorithm1，全部通過。

同儕紀錄：sources/notes/root-reinforcement-basics-peer-20261110.md，SHA91806d160f6eeb74bf62db38161a99b9b41a743d42237122bbda02a8436b14af。

正式稿與通過的draft只有status從draft改為ready：content/lessons/reinforcement-basics.json，SHA6e08201f71cea1f8a4c68eb11d6da9b5a439d2d5132506edfaaa416737b83ce6。

## 後續邊界

Cf-WkM-Xef0、pibO_5JhQ4U、9H3ShV57lHs 已取得公開字幕和影片。本批不替它們標示 complete；接續分別製作 Actor-Critic、稀疏獎勵與模仿學習的完整來源講義。
