# 推論算力講義：root 全文與圖文覆核

日期：2026-11-10
講義：reasoning-scaling
結果：PASS
最終草稿：.qa/reasoning-scaling-draft.json
SHA-256：80366201ab50d7fd5dc270c29dd7adb1476d53376312cda3c8ba0a5a5ff83be2

## 實際閱讀範圍

逐節閱讀全部 25 節及 14 題，包含各題選項、正解與解說。全文初讀以 dc852dc03767992f56c46cb2ca0b8cb9211cb74bb2cd1dc9b0f948a8905fa8c4 為準，最終版再作完整結構比對；唯一變更為 verification-arithmetic 的 4596 秒圖說兩個數學式，已逐字覆核。

全文讀過作者來源紀錄 reasoning-reading-20261110.md（6bf3243f658ccaa617f8b7ff8b5e0b7a5148ac629286173401917f16147abb57）、primary-acquisition JSON（07617eafaedda5cbe1189f0bdee2117ba1ce9184a15a815571503187d57a253c）及最終 scoped render 報告。作者完整讀完 2266 段原片字幕與兩份官方 PDF、檢視 63 張候選幀的工作，保留在其獨立紀錄中。

root 本輪直接讀取下列第一手文字：

- CoT decoding 2402.10200v1：PDF 3–5 頁。首 token 分支、後續 greedy、原始 trace 中答案 token 的 top-1 − top-2 平均 margin。
- Math-Shepherd 2312.08935v1：PDF 3–6 頁。ORM/PRM、soft/hard labels、8 次 completer、min reduction 與同答案加權。
- Compute-optimal TTC 2408.03314v1：PDF 3–6 頁。Codey、2048 次抽樣、五個難度區間、兩折交叉驗證、難度探測成本。
- Large Language Monkeys 2407.21787v1：PDF 3–4 頁。coverage、最後答案選擇與逐題 pass@k 的定義。
- Hugging Face 官方嵌入文章 https://huggingfaceh4-blogpost-scaling-test-time-compute.hf.space/ ：220 行全文。1B generator、8B PRM、五 seeds、temperature 0.8、last reduction、beam 與 DVTS。

## 原尺寸圖文檢查

本輪 root 個別原尺寸查看八張實際影片幀，均由 view_image 成功回傳圖像後直接檢視：

| 秒數 | 圖像 SHA-256 | 核對結果 |
|---|---|---|
| 530 | 409eff92f1a391012ae0c878f4b07b9a5ccd570ee3310335aa25603d03495640 | 訓練與測試算量軸、等 Elo 曲線吻合圖說。 |
| 695 | f63bbc6c13200ac2dbde51f555169fb921cde2415f5bc9b8d0f253b7bb5fb029 | Few-shot 與 zero-shot 的 16→8→4 顆球例子正確。 |
| 975 | ea13ff58a3fdbb367196ba6fc5657162a3f108935388b2ffdbea05b9eca87eb2 | 原圖 55200 上界、56250 下界標記確實反向；正文改算成立的界限。 |
| 1225 | a1bfd3e444187f8099aa9ac51bcabb3fcae0477ab11087f66b859044a61a80f2 | MATH oracle verifier、Coverage/pass@k、1–10000 抽樣軸。 |
| 2108 | 143267990822e09f3946a6a66c36229273ba1ea61b734f4bb2c1f01ca7b43b82 | 課堂 2/3、1/3 soft label；正文另核原論文 hard-label 實驗。 |
| 2296 | a6f7513693a7a2c98e5c95dd061be7ed44d9c018bd9b18d3846b36475eadae1d | majority、weighted best-of-N、beam、DVTS 四線及模型 baseline。 |
| 2379 | 02e6fcaccaea607fd1c5cd3956f3c87a0a9e767a85d2b398aef97f6b9caee4b8 | 失敗 rollout：12/21→12/22，沿途節點只增訪問數。 |
| 4596 | fc4481d9cc41f50342cf21b44bbfc4103510554b4be92301038e59ccd4b59dfa | 120×450=54000 下界成立，456×123 重算一致。 |

兩張計算圖 candidate-selection.png、budget-allocation.png 已在本輪較早的數值覆核中原尺寸逐張查看，分組、曲線、圖例與 results.json 相符。

## 程式與結果

root 已全文閱讀 experiments/reasoning_scaling_examples.py 共 266 行（8ae3990dab33cfb08d4cb7f70746dac5b3cc3c4e03a2c415499da16f4d54612b），並讀完 results.json 全部語意欄位及 40 個 checks（cd2a3ed43a36b73260e301d266a108de1d96d9b62cf4751b6c1dbf3d271e2d01）。原實跑 process 9067c76f592f4f888d2a0895f2a79f43，exit 0，cursor 243，輸出已讀完。另全文閱讀 math-cross-reasoning-scaling-20261110.md，149 項獨立核算全過。

高影響數值與條件均吻合：

- 三類 iid、多項分布、均勻平手規則；coverage、plurality、weighted vote、highest score 分別計算。
- 正解為 modal class 時 N=64 選中率 0.660595914341；錯類 modal 時為 0.198892718472。
- 高分錯類使最高單筆分數規則成功率成為 0.9^N−0.5^N；N=64 約 0.001179。
- PRM soft-label BCE 相加的 logits 梯度為 −1/6、+1/6；聚合 min/product/last 分別選 B/A/C。
- 全域 beam 與分開子樹各實際生成／評分 9 節點，末端選 19 與 20；完整預設樹含根 16 節點。
- 1B/8B 的簡化 dense 2P 成本分別寫明 prompt cache 條件，未把 FLOPs 寫成實測延遲。
- 六次機會 2+4 的設計期望 1.5504、另一組已知機率下期望 1.41549375。
- 難度組成反轉、同題配對 60→68%、十萬額外 tokens／八題淨增＝12500 tokens。

## 找到並修正的問題

4596 秒圖說的兩個乘法式原來有 tab／times 跳脫損壞，且缺有效數學分隔符。作者已只修正該圖說；root 重新讀取最終草稿確認差異。最新 render 報告 SHA b2d1fbb903f1ace7def9463ebc5353ac17ec4be60170369ce955f517c95f4a7f：92 式、23 圖、81 本機引用、HTML 保留與零 issues 全過。

## 接入

25 節／14 題／21 原片幀＋2 計算圖通過內容覆核，保留既有七個 section anchors。可由作者以只變更 status 的方式正式化。正式檔 SHA、共用來源整合及桌面／手機瀏覽檢查另接入 phase15。
