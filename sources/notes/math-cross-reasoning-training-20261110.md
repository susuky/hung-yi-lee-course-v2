# Reasoning Training：全文、數學、原圖與原論文交叉覆核

日期：2026-11-10；覆核者：math_lessons；結論：通過。

## 固定版本與實際閱讀範圍

- 講義：.qa/reasoning-training-draft.json，SHA cbb5ff79a444e2747628a0c91208b760b23897e24657ab0e2fc3fde3cdcd3a63。29 節正文、16 題題目／選項／解析全部逐段讀完。原固定稿 3f02c652723cf98d3f17602303b557e290b7b96059056055ed148d4babd3f5f7 的全文已讀；最終稿另逐項核對 9 節與一項 sources.read 的精確修訂。
- 程式：experiments/reasoning_training_examples.py，現行 275 行全部讀完。實跑 SHA 5e3f3987db6c3abb79453478ee4c3c5d9387279028b4de83cf9f9570bb7e53b4；現行 SHA 441b7f19430054489fbbe7db57be07f839121b7539a1a577b1e9bec6b4f91226。現行版本只統一左右圖顏色與 symlog 軸範圍 0–5000，數值部分未變。
- 結果：experiments/output/reasoning-training/results.json，SHA 95c85f999453fdcef590e003005c4179a19d0a0eaa77815e12d03d304e6aa8d8，全部 1,508 行已按語義欄位展開讀完，含三組各 13 個 checkpoint。原實跑 32 項檢查全部通過。
- 原實跑 process d06a6c48b4de4862be250ee2af4e77da，exit 0，cursor 222 已讀完。覆核沒有重跑 5,000 步優化。
- 作者負責的全片 2,266 段字幕與 61 頁課程 PDF 閱讀紀錄另存來源帳。本次 peer 實際閱讀範圍為上述完整講義、程式與保存結果、全部採用圖片及下列原論文指定頁面。

## 獨立計算
使用 JavaScript 重新由直接加總、softmax Jacobian 與成對機率推導，完成 294 項數值核對，全數通過；最大絕對差 8.23e−11（原 finite-difference 導數）。完整逐項結果在 .qa/math-reasoning-training-independent-review.json。未重跑 5,000 步優化。

1. Mask 的分母分別為 6、5，loss 分別為 0.6763675859343712、0.6283829567464144；逐位置 8×4 梯度皆吻合。程式用獨立 per-position logits 示範直接 loss 梯度；共享網路中，作為前文的 token 仍可經後續預測收到間接梯度。
2. 固定順序先合併前兩個數的 DFS，拜訪根與 6 個子節點共 7 個狀態；成功路徑為 (2+3)×4=20。所有保留算式真值與撤回事件也逐一讀過。
3. 四個完整答案的 J=E_p[r]−β KL(p||p_ref)，使用完整 Jacobian 推得梯度 p_j(r_j−E r)−β p_j(log(p_j/p_ref,j)−KL)。初始 reward 梯度為 (.04,.12,−.10,−.06)，指定點的梯度與作者有限差分一致。
4. 正參考機率、β=.2 時，Lagrange 條件給 p*∝p_ref exp(r/β)。解析解 (.2434388867,.7303166602,.0164027832,.0098416699)，與保存的 5,000 步結果最大差 8.7548831e−6。逐一重算三方法全部 39 個 checkpoint 的機率和、reward、KL、各自目標值，以及最後 logits 對應機率。SFT 對正確答案 A:B 的目標比為 3:1；有 KL 的 reward 最優比依參考分布為 1:3。純 reward 在兩個正確答案間具有多個最優分配，保存的結果是指定初始化與 logit gradient ascent 的路徑。
5. 固定 group [A,B,C,C] 的 reward 為 [1,1,0,0]，母體標準差 .5，advantage [1,1,−1,−1]；在 old policy 處，這一組已抽樣 surrogate 的梯度 (.25,.25,−.5,0) 正確。此核對以 group 與 advantage 固定為條件。
6. 六個 PPO clipping 例子的值及導數正負號正確：正 advantage 在 ratio>1.2 封頂，負 advantage 在 ratio<.8 封底。
7. κ=p_ref/p−log(p_ref/p)−1 逐項非負；以 current p 加權的期望 .4393320641 等於 KL(p||p_ref)，以 old 分布加權則為 .7632495018。兩個期望的取樣分布已明確分列。
8. 稀疏成功率 .005 的五種 group size，無成功／至少一次成功機率重算正確。全零 reward 組的中心化 advantage 為零。
9. PPM 的 2×2 共四組正負步驟配對，Bradley–Terry 平均 loss=.4237107816；四個 score 梯度 (−.1608485478,−.1832811419,.1889140084,.1552156813) 正確。

10. 表格的差值逐一核算：Journey 38.6→47.0 為 8.4 個百分點，34.8→42.8 為 8.0；R1 Table 6 的五項差值依序為 25.6、23.3、2.7、7.1、17.0 個百分點。原始條件與表格數字另按下列 PDF 頁面核對。

## 逐節敘事與練習

已讀的 29 節 ID：choices、demonstration、mask-selection、trace-verification、recovery、search-serialization、journey、rstar-policy-and-ppm、teacher-traces、s1-data-and-budget、reward、four-complete-answers、reward-gradient、kl-optimum、objective-comparison、group-relative、clipped-update、sample-kl、sparse-reward、r1-zero、r1-zero-metrics、pipeline、reasoning-rl-stage、rejection-sampling-sft、final-rl、r1-distillation、behavior-and-evidence、evaluation、experiment。

Teacher forcing 的已記錄前綴、mask 保留／不保留位置、搜尋的撤回資料、policy SFT 與 PPM 分數學習、四個完整答案的精確期望、GRPO 固定 group 的 surrogate、clipping 正負方向、current 分布下的 KL 期望，以及 R1 各階段的權重起點和資料來源均能接回正文算例。16 題的正確選項文字及解析已逐題核對，沒有待修數學項。

## 21 張採用圖片逐張核對

以下 20 張均以原尺寸單獨顯示檢視，位於 assets/frames/bJFtcwLSNxI/：

- frame-000636.webp：choices
- frame-002465.webp：demonstration
- frame-002532.webp：trace-verification
- frame-002580.webp：trace-verification
- frame-002826.webp：recovery
- frame-003098.webp：search-serialization
- frame-003169.webp：journey
- frame-002637.webp：rstar-policy-and-ppm
- frame-002705.webp：rstar-policy-and-ppm
- frame-003226.webp：teacher-traces
- frame-003365.webp：reward
- frame-003468.webp：r1-zero
- frame-003508.webp：r1-zero-metrics
- frame-003878.webp：pipeline
- frame-003931.webp：reasoning-rl-stage
- frame-004110.webp：rejection-sampling-sft
- frame-003300.webp：r1-distillation
- frame-004240.webp：r1-distillation
- frame-004364.webp：behavior-and-evidence
- frame-004155.webp：behavior-and-evidence

另外實際查看 assets/experiments/reasoning-training/policy-objectives.png。三方法顏色在兩側一致，左圖步數軸從 0 開始，右側三個完整機率分布與保存結果一致。

原圖要點：636 秒是上下分區；3508 秒紅線圖例確為 cons@16；3878／3931／4110 秒的 A→B、B 生成資料後從 V3-Base 重訓 C 及最終 RL 箭頭一致；3300／4240 秒兩張原表數字逐欄核對；4155 秒輸入 strrawberry 有四個 r；4364 秒為 V3-Base 反思示例。全部採用圖說與圖面對應。

## 第一手來源閱讀

下列都是已保存原 PDF 的對應文字頁，頁碼以 PDF 一起始計算；逐頁全文實讀，公式及數字回對講義：

| 原論文／版本 | 本次 peer 已讀頁面 | 核對內容 |
| --- | --- | --- |
| sources/papers/reasoning-2404.03683v1.pdf | 3–6、13 | SoS 的搜尋序列、500k 搜尋軌跡中 285k 解出題目、Optimal Paths 的 500k 成功解法、250M GPT-Neo、兩組 50k 更新／per-GPU batch 24 |
| sources/papers/reasoning-2410.18982v1.pdf | 15–18 | Journey／Shortcut 同樹配對、327 組、三 epochs、兩個 DeepSeekMath-7B SFT 起點、500 題 MATH test 切分及 Table 6 |
| sources/papers/reasoning-2501.04519v1.pdf | 3–6 | rStar 執行程式候選、MCTS、成功路徑平均 Q 排序、PPM 的成敗篩選與兩正兩負配對、末步完整軌跡例外 |
| sources/papers/reasoning-2501.19393v1.pdf | 2–4 | s1 原始 59,029 問題池、品質／難度／多樣性、1k 資料、Qwen2.5-32B-Instruct 起點與 budget forcing |
| sources/papers/reasoning-2501.12948v1.pdf | 4–11、14–15 | R1 v1 的整回答 GRPO 簡寫、準確度／格式 reward、Table 2、cold start、600k＋200k、回到 Base 做兩 epochs、最終 RL、蒸餾起點、Table 5／6 與超過 10k RL 步 |
| sources/papers/reasoning-2503.20783v1.pdf | 2–6 | Base 與提示模板的條件、V3-Base 反思示例、p6 Eq(3) 的逐 token 機率比及每回答長度平均 |

上述每份文字檔路徑為同名 PDF 去掉 .pdf 後接 -text.json，schema 為 pages:[{page:1,text:...}]。R1 v1 p5 Eq(1)–(2)以完整 output 的機率簡寫；講義的逐 token 展開已直接引用 2503.20783v1 p6 Eq(3)，兩個例子的記號定位清楚。

## 本輪已完成修訂

1. choices 的 636 秒圖說由「右半部」改成「下半部」。
2. demonstration 圖說由「正確的前綴」改成「已記錄的前綴」，包含修復示範中的錯誤／撤回步驟。
3. SoS 寫出 500k／285k 與 50k 更新、per-GPU batch 24；訓練 token 成本改成可進一步對照的實際記錄項。
4. Journey 加入 500 題測試集條件。
5. rStar 明列通往正確／錯誤答案的正負候選篩選，以及末步完整軌跡平均 Q 的處理。
6. token 版 GRPO 直接引 2503.20783v1 p6；R1 Table 2、Table 6、§2.3.2 的連結分別定位 p7、p15、p10，rStar 定位 p6。

最終上述 delta 已實讀通過。數值、完整題解、圖片、所引方法與表格均無待修項，可進入正式化及主站整合。
