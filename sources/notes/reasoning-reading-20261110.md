# Reasoning：來源閱讀、原幀與實作紀錄

日期：2026-11-10  
作者：learning_methods  
主來源：bJFtcwLSNxI，78:29.1  
講義：reasoning-scaling、reasoning-training  
目前階段：兩篇全文、數值與圖文交叉覆核通過，正式 ready；共同完整覆蓋 bJFtcwLSNxI。

## 原課程與完整閱讀範圍

官方課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php  
課表列：ml2025-spring-t01-r011，4/25。  
原片：https://www.youtube.com/watch?v=bJFtcwLSNxI  
媒體：sources/video/bJFtcwLSNxI.mp4，1280×720，4709.1 秒，41,466,166 bytes。

- 作者繁中字幕 sources/transcripts/bJFtcwLSNxI.zh-TW.json：2,266 段全部讀完，0–4708.76 秒。
- 字幕 SHA：0b92b53ed7c1b2a05ddab1421232be0e2ec33e205080de21cd7ad1485f5e0edd。
- sources/pdf/ml2025-reasoning.pdf：61 頁文字完整讀完；PDF SHA b3a3ffad8ba4640bcf53322e70a4ab57839eec3fbbe3858bd7ec48ce87996a03。61 張標準投影片已存在 assets/slides/ml2025-reasoning/。
- sources/pdf/ml2025-reason-shorter.pdf：18 頁文字完整讀完，作為長度與評估補充。其另一支影片保留獨立閱讀狀態。
- 逐次字幕範圍、頁數、文字檔 SHA 與原始 process/cursor 保存於 reasoning-reading-checkpoint-20261110.json。

前段推論策略、候選選擇、驗證器與搜尋，以及最後長度例子收進 reasoning-scaling。中後段模仿、搜尋軌跡、蒸餾、結果獎勵與 R1 全流程收進 reasoning-training。兩篇共同覆蓋主影片全段。

## 第一手來源的實際閱讀

PDF 路徑皆為 sources/papers/reasoning-<arxiv版本>.pdf；逐檔 SHA、頁數及文字檔 SHA 保存於 reasoning-primary-acquisition-20261110.json。

| 原文版本 | 實際讀取範圍 | 用於正文的核對 |
|---|---|---|
| 2501.12948v1，DeepSeek-R1 | PDF 1–16 頁完整主文 | GRPO、R1-Zero rewards、Fig2 cons@16、Table2 cons@64、A/B/C 及蒸餾流程 |
| 2402.10200v1，CoT decoding | PDF 3–6 頁 | 首 token top-k，其餘 greedy；答案位置 top-1−top-2 margin |
| 2312.08935v1，Math-Shepherd | HTML §3 全部及 §4 設定起始，retrieved lines 91–186 | soft/hard estimation、8 次 rollout 的 hard labels、min reduction |
| 2404.03683v1，Stream of Search | PDF 3–6、13 頁；另讀 HTML §3、§5 設定／結果 | SoS 500k含285k成功、OP 500k成功；250M GPT-Neo、兩組50k更新/per-GPU batch24 |
| 2410.18982v1，Journey | PDF 7–18 頁 | §§6.6–6.8、327 組同樹配對、兩個 SFT 起點、Table6 |
| 2501.04519v1，rStar-Math | PDF 3–6 頁 | MCTS、程式執行、policy 成功路徑 SFT、PPM Bradley–Terry |
| 2501.19393v1，s1 | PDF 2–4 頁 | 資料品質／難度／多樣性、1k SFT、budget forcing |
| 2503.20783v1，Understanding R1-Zero-Like Training | PDF 2–6 頁 | Base 行為、模板、Fig4 反思範例、token GRPO 定義 |
| 2408.03314v1，Compute-optimal TTC | PDF 3–6 頁；HTML introduction／§2 起始 | 2,048 次難度估計、五區間、兩折選策略、成本條件 |
| 2407.21787v1，Large Language Monkeys | HTML introduction、§2 至 §2.1 | 候選覆蓋率與最後選中率 |
| Hugging Face H4 官方 TTC 文章 | 官方嵌入頁 220 行全文 | 1B 生成器＋8B PRM、MATH-500、五 seeds、last reduction、beam／DVTS |

另下載的 2203.11171v1、2305.20050v1 未列入本篇已閱讀引用範圍。

## 原片與原文的精確化

1. 原片 975 秒的 120×460=55,200 低於 56,088，圖中稱為上界；125×450=56,250 高於 56,088，圖中稱為下界。正文及練習改用成立的 54,000≤56,088≤59,800。
2. 1+1 的二進位結果是 10；字幕誤成 110。最後乘法下界 54,000 也有字幕誤成 540,000 的位置，採原圖與實算。
3. 原課前半 Supervised CoT 指長 prompt 的引導；參數 SFT 在另一篇明確另起目標函數。
4. CoT decoding 的 confidence 使用原 trace 中答案位置的 top-1／top-2 機率差；原法首 token 分支後接 greedy。
5. Math-Shepherd 課堂圖用 2/3、1/3 soft labels；原文實驗使用 N=8 hard estimation。正文與算例分別指出。
6. Rollout 完成率以後續政策為條件；本篇提供局部正確值 .25 與可修復錯誤前綴值 .8 的明確例子。
7. rStar-Math 成功路徑更新 policy 的 SFT；好壞步驟比較更新 scalar PPM 的 Bradley–Terry 目標。
8. Journey 的兩欄是同一 DeepSeekMath-7B base 的兩個 SFT 起點；327 組同樹配對、三 epochs，差值為 8.4／8.0 個百分點。
9. 原片 3508 秒紅線是 cons@16；R1 Table2 的 86.7 是 cons@64，正文保留各自預算。
10. R1 B 生成約 600k 推理資料，另合約 200k 一般任務資料；C 從 V3-Base 重新做 SFT。一般資料包括沿用 V3 SFT 與 V3 生成來源。
11. R1 model-judge 的相關原文會把 ground truth 與 prediction 送入評判，正文沿此輸入條件。
12. R1 Table6 的 Qwen-32B 直接 RL 與蒸餾有不同資料與訓練配置，將差值表與成本條件放在一起。
13. strrawberry 含四個 r，strawberry 含三個；圖說保留原輸入拼字。

## 原幀與計算圖

sources/notes/reasoning-frame-review-20261110.json 保存所有 63 張候選的原尺寸查看結果、逐張 SHA、內容觀察及採用位置。初次抽 60 張，另外補 3595、4093、4110 秒三張。41 張採用幀均有本機放大連結與獨立時間碼。

- reasoning-scaling：21 張原幀＋2 張計算圖。
- reasoning-training：20 張原幀＋1 張計算圖。
- candidate-selection.png：覆蓋率上升與最高單筆分數選中率下降；全部座標、圖例與四曲線已核。
- budget-allocation.png：五種六次候選配置，設計與評估機率下的解析期望；未宣稱抽樣測試集結果。
- policy-objectives.png：三目標正確率曲線與最後四答案分布；左右顏色一致，symlog 範圍 0–5000，最終 SHA 9912788412421e1cbc1c64e5ad3600e59105f77477e7379914460aecdc398e92。

## 可重跑實作與驗證

### 推論與搜尋

- experiments/reasoning_scaling_examples.py，266 行全文。
- SHA 8ae3990dab33cfb08d4cb7f70746dac5b3cc3c4e03a2c415499da16f4d54612b。
- experiments/output/reasoning-scaling/results.json，778 行全文，SHA cd2a3ed43a36b73260e301d266a108de1d96d9b62cf4751b6c1dbf3d271e2d01。
- 原 process 9067c76f592f4f888d2a0895f2a79f43，exit 0，cursor 243，輸出已讀完，40 checks 全過。
- 精確多項分布枚舉三類 iid 候選、uniform tie、答案正規化、margin、PRM BCE、beam／子樹、dense 2P 成本、難度混合與配對成敗。
- 每種搜尋實際生成／評分 9 節點；完整預設樹含根為 16 節點。
- Prompt cache 成本例使用因果評分器；FLOPs 與實際延遲分列。

### 參數更新

- experiments/reasoning_training_examples.py，現行 275 行，SHA 441b7f19430054489fbbe7db57be07f839121b7539a1a577b1e9bec6b4f91226。
- 主實跑 273 行版本 SHA 5e3f3987db6c3abb79453478ee4c3c5d9387279028b4de83cf9f9570bb7e53b4。
- experiments/output/reasoning-training/results.json，1,508 行全部讀完，SHA 95c85f999453fdcef590e003005c4179a19d0a0eaa77815e12d03d304e6aa8d8。
- 成功原 process d06a6c48b4de4862be250ee2af4e77da，exit 0，cursor 222，輸出已讀完，32 checks 全過。
- 初次 2,000 步未達設定的 KL 解誤差門檻；檢查收斂後，三組統一延長到 5,000 步。保存三組各 13 個 checkpoint。
- 成功結果之後只統一圖色與 symlog 橫軸；plot-only process 11a4a3b51d1a4d88afd97678785660c9，exit 0，cursor 74，未重跑最佳化。
- Mask 實驗使用獨立 per-position logits；正文另說明 Transformer 中後續 context 梯度。
- GRPO 小例固定已抽到的 group 與 advantage，核對其 surrogate；κ 的 KL 等值期望明定 current sampling。
- 純 reward 的正解最優分配不唯一，保存結果屬指定初始化與 logit gradient ascent 路徑。

## 交叉覆核
- root-reasoning-scaling-peer-20261110.md：全部25節14題、數值程式與完整結果、2實算圖、530/695/975/1225/2108/2296/2379/4596八原幀與指定primary覆核通過；SHA cf16dd240aace7b946d5ab933207b3f7a44fcf9690bfde8d883c22e1d41172bb。
- math-cross-reasoning-training-20261110.md 最終全文版：全部29節16題、20原幀+1實算圖、6份primary指定頁與最後來源修訂通過；SHA 991fddf088927ae14a859e97cedc9d1db1c9a263760696944e3aeaa4c2c53738。

- math-cross-reasoning-scaling-20261110.md：完整 266 行程式／778 行結果，149 項獨立 BigInt 動態規劃與代數核對，PASS。
- math-cross-reasoning-training-20261110.md：完整 275 行程式／1508 行結果，294 項獨立 Jacobian／直接加總，PASS；三組全部 39 個 checkpoints 已核。
- root 已完整讀兩份數值程式／結果與三張計算圖；講義全文、原幀與 primary 的最終覆核另存 root peer。

## 渲染與銜接

兩篇保留原有 13 個 section anchors。互連採 #/lesson/<id>?section=<section>。表格使用既有 table-scroll，最大固定寬 700px，供手機水平捲動。

最終正式稿 scoped render：
- reasoning-scaling：25 節／14 題，92 式、23 圖、81 引用。
- reasoning-training：29 節／16 題，91 式、21 圖、79 引用。
- 兩篇 HTML→KaTeX 公式保留與本機引用通過。Training 第 7 題的純文字公式曾誤用 HTML entity，已改為原始 > 並重新通過。

執行命令：

    .venv/Scripts/python.exe experiments/reasoning_scaling_examples.py
    .venv/Scripts/python.exe experiments/reasoning_training_examples.py
    .venv/Scripts/python.exe .qa/validate-self-improving-render.py content/lessons/reasoning-scaling.json
    .venv/Scripts/python.exe .qa/validate-self-improving-render.py content/lessons/reasoning-training.json

正式化只把 peer 通過稿的 status 改成 ready：
- content/lessons/reasoning-scaling.json：8f31372a066a7c5a4d7851e5e5560ff553aabf8f1230f1cf6005d8cf224c9c26。
- content/lessons/reasoning-training.json：529c87683bb6aa6da4cf54830f64f36419dbb03adf7e5860e89c4e4732d46e07。
- 4596秒圖說修正兩個乘法式的JSON跳脫；全稿另掃描tab/控制字元無殘留。
- Training精確化636下半部、已記錄前綴、SoS成敗資料與更新預算、Journey測試切分、rStar成敗篩選及末步完整軌跡Q、token GRPO明引2503.20783v1p6，並定位R1原表頁碼。

正文展示3段Python已實際執行，報告 .qa/reasoning-snippets-20261110.json，SHA180d5a29ce98138c9db38b6db777a9ba36f5f5788aa091fd5426ce70099df7b2。原process19cd122ad7ca409abda7dec37fefb154，exit0，cursor4746，完整輸出已讀。涵蓋答案正規化、可調候選/預算/搜尋、三個β的policy更新；主實驗的固定重現結果保持原紀錄。最後文字修訂未改這3段程式。

單一production：sources/production/author-reasoning-20261110.json。
交接：sources/notes/reasoning-integration-20261110.json。
別讓「推理」大型語言模型想太多（18頁PDF）的材料標題由封面核定；對應ip3XnTpcxoA影片留待下一輪完整讀取。
共享catalog/index/routes/build/UI由root整合。
