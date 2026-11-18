# 推理效率：內容、來源與數值複核

結論：已讀版本通過。26 節正文、16 題與解析完整閱讀；原論文採用段落、原片代表畫面及八組算例一致。正式整合時依交接清單核對最終檔案 SHA。

## 本次實際閱讀範圍

- 原草稿：.qa/reasoning-efficiency-draft.json，SHA c9d2634a3bca651554cc67aa1d3e8a417841d4cb8f6bf69804de601e0b7cfc98。完整讀取 26 節與 16 題。
- 後續草稿：30533a60182fef368fae63487e95957a02a895c7f48bd0c9e4aebf9f808aad88。逐項讀完 8 節文字差異、第 14 題措辭與 updated 日期；其餘內容相同。日期採檔案現行的 2026-11-11。
- 程式 experiments/reasoning_efficiency_examples.py：原版 395 行完整讀取，SHA b15425de35005a03188df03031d2029d2033bf0cb9edd7485188604485dac417。
- 現行程式 SHA 08716fafb0ccce1ea9929c54c400602e33ea9e7caf1e59fa7c7a5eea4a4e42ac。正規化 LF/CRLF 後，僅第 373–374 行圖表文字改為 Assumed success probability / Assumed success curves for this example；數值運算、參數與更新流程相同。
- experiments/output/reasoning-efficiency/results.json：1,860 行、8 組資料完整讀取，包含 6 組各 9 個更新紀錄，共 54 列。SHA d323b6374c7a14da7bec01113868147589701fe6777a76751432901400657105。
- 作者完整字幕與投影片閱讀紀錄另見 reasoning-efficiency-reading-20261110.md；作者範圍為全片 606 cues、18 頁官方投影片、30 張逐張檢視候選原幀，採用 13 張。root 的影片圖像複核範圍列於下節。

## 原始來源

以下均讀取已保存 PDF 的完整指定頁文字：

| arXiv 版本 | 本次讀取 PDF 頁 | 核對內容 |
| --- | --- | --- |
| 2502.12215v1 | 2–4 | 同題五次生成的長度排名、六模型、四資料集、0.7 溫度與 32K 上限 |
| 2502.18600v1 | 3–5 | CoD 提示、five words、Claude 固定版本、Tables 1–4 的正確率、tokens 與延遲 |
| 2502.18080v1 | 6–8 | 1.3K 題／3.9K 種子回答、50K 題三種 effort、約 26K 筆最短正確示範、回基礎 instruct 模型微調 |
| 2405.14838v1 | 3–5 | 前端實際刪除、線性 schedule、幾何 offset、optimizer state 重設、Tables 2–3 |
| 2501.12570v1 | 5 | 參考模型平均、長度倒數項、原印式平均缺少 1/K、policy gradient |
| 2501.12599v1 | 6–7 | 全組 min/max、錯答正 bonus 截零、等長歸零、warmup、同題八樣本 shortest rejection |
| 2502.04463v1 | 3–4 | 正確回答條件下的 mean/std、sigmoid、alpha 範圍、採樣後回饋與策略梯度 |
| 2503.04697v1 | 3–7 | Exact/Max、delta=.5、模型與資料、訓練條件、Figure 4–5 與帶符號平均偏差 |

另外實際開圖讀取 L1 PDF 第 4、7 頁，以及 Pruner PDF 第 5 頁。

固定官方 L1 commit：294b0b19bdd8aa1938ea4c5d7b1a408afbcf9408。
本次讀取 main_ppo.py 第 1–110 行、math_reward.py 第 1–180 行、完整 33 行純函式對照程式與全部 12 列／24 個函式對照值。確認 response attention mask 計整段有效輸出，Exact 的程式斜率為 1/3000，Max 等效斜率 .001；原論文 Exact .0003 與本文算例 .001 各自明列。

## 圖像

root 實際以原尺寸開啟 ip3XnTpcxoA 的 8 張原幀：
158、250、376、576、623、944、1008、1066 秒。

核對同題排名、CoD 圖的 words/tokens、最短正解篩選、反向數字乘法的刪除順序、三種相對長度回饋、L1 的輸出計數與平均長度誤差圖。每張在文章均有原片時間連結。

三張實算圖都已實際開啟：
- shortest-correct-cost.png：SHA 25d4bbb36fbe38b32e44815b0b51b636c946bf0b9461ff01d90b9827b705da16。
- length-rewards.png：SHA 9ae5dd0a24448e1cce632952e3f7dece3041ef75be65f4b6836140207cc4d279。
- budget-allocation.png：原版已看；假設標籤修訂版亦重新實看，現行 SHA 49fabcfef84a0a731007caafb9d60171b728ad398165e5ea42d78aab70711f9c。

## 獨立數值核算

獨立程式：.qa/root-reasoning-efficiency-numerical-peer-20261110.py。
執行時 SHA c3ce1a98a68966c61d8508e7640d77c3759c46db101d3ae9e5c61a5606b41fd4。

輸出：.qa/root-reasoning-efficiency-numerical-peer-20261110.json。
SHA 7392dfddab6610dc1471558845c07c2d9ae3323734e0eaf68f7630916c8e535e。
原程序 53279dc7334044d7b2e2fd7158701c42，exit 0，cursor 763，輸出已讀完。

420 項獨立檢查全部通過。此程式直接讀保存結果，使用 Python 標準函式庫重算：
- 題型混合與固定權重；CoD 四列原表的差值與比例。
- K=1、2、4、8 的全部候選組合、條件保留分布與生成成本；題型保留率。
- 四個移除階段的實際序列、mask、前綴、schedule、幾何分布與 NLL。
- Pruner/Kimi/Arora 的每份 reward 與已明定邊界。
- 六個策略的 reward、解析分布、目標值、平均長度、正確率、超限率。
- 全部 54 個紀錄的機率總和、目標值與 J*−J(p)=beta KL(p||p*)；六座標獨立有限差分。
- 帶符號平均與絕對誤差、硬截斷全部請求分母、context 預算。
- 27 種跨題配置的枚舉最優解，以及官方 24 個函式數值。

root 未重新執行六組 8,000 次更新。420 項核算綁定原 b154 程式與 d323 結果；後續 08716 程式的兩個圖標籤差異已逐行確認，數值結論沿用同一份結果。

## 修訂確認

假設資料在題型混合與預算分配開頭均明示；預算圖也在圖內標示 Assumed。用「六份候選回答」解釋可選回答範圍。正文保留可重跑命令、實際數值與解析解，測試清單保存在驗收檔。五樣本原始方法的 PDF 連結指向第 4 頁。

待正式整合：核對 final status-only 檔、來源與字幕索引、路線，以及桌機／手機瀏覽器呈現。此文件只記上述已實際完成的內容與數值複核。
