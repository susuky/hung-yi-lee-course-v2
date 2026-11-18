# MAML 數值範例交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
結果：通過；本紀錄範圍為數值程式與推導，供 Meta-learning 講義整合。

## 實際閱讀

- experiments/meta_learning_examples.py，1–173 行全文。SHA-256: f156506442a790a4ff076bb87991683ffbf6ebf896fdeac9cbd6fa9b609f7b46。
- experiments/output/meta-learning/results.json：unequal_curvature、gradient_checks、learned_sample_weights、learned_teacher 四組完整輸出。
- 以封閉式推導獨立核對；作者原程式中的 PyTorch 與有限差分輸出吻合，未另重跑同一批測試。

## 一步 MAML

各任務的 support/query 都設定為 L_t(θ)=a_t(θ−t)^2/2，外層採兩任務 query loss 的加總；(t,a)=(0,1),(4,4)。

一步更新 θ'_t=t+(1−αa_t)(φ−t)，因此外層目標為 Σ a_t(1−αa_t)^2(φ−t)^2/2。
α=.2 時等於 [.64φ²+.16(φ−4)²]/2，最優初始值 .8，目標值 1.024。
直接合併原任務 loss 的最優值為 3.2；由該點做同樣一步更新，外層目標為 3.328。三個數字均與輸出相符。

完整外層梯度是 Σ a_t(1−αa_t)^2(φ−t)；FOMAML 對內層梯度停止微分，保留更新中 θ 對 φ 的 identity path，得到 Σ a_t(1−αa_t)(φ−t)。
α=.2 時完整梯度零點 .8，FO 零點 2；φ=.8 時 FO 梯度 −1.92，而 φ=2 時完整梯度 .96。

α=.4、φ=0 時，第二任務的一步 Jacobian=1−.4×4=−.6，完整梯度 −5.76，FO +9.6。方向相反來自被省去的負 Jacobian；該步長仍在這個任務的二次函數穩定範圍 (0,.5) 內。
多步閉式中的指數也正確：k 步後完整梯度包含 (1−αa)^(2k)，FO 包含 (1−αa)^k。

α 的有限差分結果也與閉式吻合；φ=0、α=.2 為 −51.2，φ=.8 為 −33.28，φ=0、α=.4 為 153.6。

## Sample reweighting

設定 θ'=θ−αΣw_i g_i，w_i 是互相獨立、未做總和正規化的權重，則 ∂L_val/∂w_i=−α g_valᵀg_i。
初始 θ=0、α=.1、g_1=−1、g_2=+1、兩權重為 1，query 目標為 1，輸出 [−.1,+.1] 正確。正文已提醒採此權重定義；若改成 softmax 權重，需要再乘上權重正規化的 Jacobian。

## 教師目標

學生初始值 0，學習率 .5，只做一次平方損失更新，教師提供目標 ψ，學生更新後為 .5ψ。
query 目標 1 時最佳教學目標 ψ=2，query loss=0；ψ=1 則 query loss=.125。
這個結果的條件是指定初始值、學習率與一步學習期間。固定 α、k 步的最優目標為 1/[1−(1−α)^k]。

## 已傳給作者的寫作條件

- 全文保持 task query loss「加總」定義；改成平均會把目標與梯度整體除以 2，最優點不變。
- 明寫 support/query 在玩具例子中使用同一二次函數。
- FO 在此指省略內層梯度的微分路徑，保留更新的 identity path。
- Sample reweighting 使用獨立未正規化權重。
- 教學目標例子固定學生初始值、學習率與更新步數。


## 18 節講義草稿全文覆讀

已全文讀取 .qa/meta-learning-draft.json，SHA-256 75c8ad7d6a4142c8a555ee1ae5c52f809b10d61358f9a6dc1c4445a42d07a58a。
18 節正文與全部 10 題、選項、解析完成覆核。分三批讀取 sections 1–6、7–12、13–18；各批 SHA 相同。
完整覆讀範圍包含任務分割、support/query、共同起點、兩個二次函數例子、full/FO、PyTorch 計算圖、預訓練對照、ANIL、optimizer、架構搜尋、資料加權、直接學習函數、episode 抽樣及評估。

核對結果：
- support/query 是任務內分割；meta-train/development/meta-test 是任務層分割，表格與文字一致。
- 每個任務從同一個 φ 各自更新，θA′ 不作為 B 的起點。
- 對稱例子 alpha=.5，M=[φ²+(φ−4)²]/8，導數 .5φ−1，最優點2。
- 不同曲率例子的目標、更新後位置、兩任務 loss 與加總都與先前獨立推導一致。
- full/FO 一步梯度的兩個與一個 (1−alpha*a) 因子正確。
- alpha=.4 時完整梯度 −5.76、FO +9.6，負 Jacobian 的方向解釋正確。
- create_graph=True 保留內層梯度對 φ 的微分；False 仍保留 theta=phi−alpha*inner_grad 的 identity path；theta 全 detach 會切斷 φ 到 query 的路徑。範例程式正確。
- 外層 beta=.5 迭代16次的封閉式為 .8*(1−.6^16)=.7997743112074035，與正文約 .799774 一致。
- Sample weights 明確限定互相獨立、未正規化，負的梯度內積導出增加權重的方向正確。
- 3-way 2-shot 加每類3筆 query 是6 support、9 query；每個 episode 重新編號與類別池留出條件一致。
- 10 題正確選項及解析皆與正文、推導相符。

結果：數學與教學銜接通過，無待修正正文項目。
