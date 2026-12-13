# Reasoning Efficiency：閱讀與實作紀錄

日期：2026-11-10  
作者：learning_methods  
講義：reasoning-efficiency  
正式講義：content/lessons/reasoning-efficiency.json  
正式 SHA256：1e0b76400a723c5cf34df894e54c647cef0d52da49e4f96a65925f6ecc70e6e1  
目前階段：26 節、16 題正式 ready；root 全文、來源、原圖與 420 項獨立數值覆核通過。最後通過的草稿為 30533a60182fef368fae63487e95957a02a895c7f48bd0c9e4aebf9f808aad88，正式稿只改 status。

## 官方完整來源

- 影片 ip3XnTpcxoA，媒體 1461.9 秒，1280×720，sources/video/ip3XnTpcxoA.mp4。
- 606 段作者繁中字幕全文逐段讀完，分段為 0–199、200–399、400–605，原 process 均 exit 0、輸出已讀完。
- 第一段從 1.48 秒開始；最後非空白 cue 到 1460.25 秒。最後空白 cue 原值到 1463.25，比媒體尾端多 1.35 秒；字幕保留原樣。
- 官方 reason_shorter.pdf 共 18 頁全文已讀。封面為「別讓『推理』大型語言模型想太多」；使用原來源檔的中文引號形式於 material display_title。
- 整段內容涵蓋：同題長度比較、四個調整位置、CoD、最短正確示範、逐步內化、相對長度 reward、LCPO/L1、長度誤差與成本曲線。末段長頸鹿類比已讀，正文以完整預算例子收束。
- 來源取得、媒體 probe、PDF/slide 與 transcript 精確 metadata：sources/notes/reasoning-efficiency-acquisition-20261110.json。
- 逐批讀取 process/cursor：sources/notes/reasoning-efficiency-reading-checkpoint-20261110.json。

## 原幀與實算圖

抽取 30 張候選原幀，30 張皆逐張以原尺寸實際查看，採用 13 張各有新內容的畫面：

110、158、250、330、376、576、623、759、849、944、1008、1066、1178 秒。

畫面路徑、SHA、view job、採用與捨棄理由全部保存於 sources/notes/reasoning-efficiency-frame-review-20261110.json。重複同一投影片且只移動游標的畫面不重複插入正文。每張採用圖皆就近配解釋，圖片點擊連本機大圖，圖說另附原片時間碼。

三張實算圖全部實際原尺寸查看：
- shortest-correct-cost：選中示範長度與全體教師生成成本，分成兩個 y 軸面板。
- length-rewards：共同 N=1000、alpha=.001 的 Exact/Max；正確與錯誤曲線、平台與歸零點皆核對。
- budget-allocation：三題假設成功率曲線、均分與按題型配置的同總額 1800 tokens。

原論文公式視覺核對：L1 PDF 第 4、7 頁；O1-Pruner 第 5 頁。已看原尺寸 PNG，存於 .qa/reasoning-efficiency-primary-visual/。

## 第一手補充來源的實際閱讀範圍

所有 PDF/text/code URL 與 SHA：sources/notes/reasoning-efficiency-primary-acquisition-20261110.json。

| 來源版本 | 已讀 PDF 頁 | 用於正文的核對 |
| --- | --- | --- |
| 2502.12215v1 | 1–4 | 同題五樣本、32K、temperature .7、六模型、四資料集 |
| 2502.18600v1 | 1–6，全文 | 5 words guideline、提示示範、四任務的 accuracy/tokens/latency |
| 2502.18080v1 | 1–8 | tag 模型、1.3K/3.9K、50K 題三種 effort、約 26K 最短正解 SFT |
| 2405.14838v1 | 1–7 | 前端刪 token、loss 條件、進度與 offset、optimizer reset、Tables 2–3 |
| 2501.12570v1 | 1–6 | 參考長度／正確率、reward、PPO 設定 |
| 2501.12599v1 | 5–8 | min/max normalization、正誤加分、等長與 warmup |
| 2502.04463v1 | 1–7 | correct-only mean/std、sigmoid reward、alpha 條件與訓練 |
| 2503.04697v1 | 1–10 | Exact/Max、訓練設定、Figure 4/5、whole response 長度 |

## 來源細節與採用決策

1. CoD 的五字是英文 words 的提示 guideline。Claude GSM8K 的 95.8%→91.4% 是下降 4.4 個百分點，與 tokens 190→39.8、latency 3.1→1.6 秒同列；沒有把原摘要的概括敘述套到所有任務。
2. TOPS 最短正解來自 low/mid/high 各一份採樣；本篇三類 iid 候選是明定的教學模型，另列教師全體生成成本與題型保留偏差。
3. Stepwise Internalization 真正移除前端推理 token，後續 context 跟著變動；本文用相同示範另算 mask-only 與 deletion 的條件機率。9×9 表示 9 位數乘 9 位數，已寫清位數；速度是 H100、batch 1 相對 No-CoT。
4. O1-Pruner 將參考統計稱 mean，原印式省了 1/K，正文與程式均明寫平均。減一讓 L=mean 時的長度項為零；對參考分布取期望通常非零，以 400/1200 兩點例子算出 1/3。
5. Arora reward 的零標準差下限與無正確回答規則在本篇明定為教學實作：population std、floor 1 token、無正答則全零。
6. L1 的 reward 平滑程度用回饋差異解釋；policy gradient 對生成機率微分，沒有把離散長度視為可微變數。
7. L1 Figure 5 原式為 (E[n]−N)/N，即帶符號平均偏差。本文另算 MAE、relative MAE 與超預算率，600/1400 的例子顯示平均偏差為 0 時，每份仍差 400。
8. L1 的 S1 對照是把 budget forcing 套在 Agentica-24K 上；與前篇 s1 原研究的訓練條件分開定位。
9. 主算例六個回答的內容／長度固定，六個 logits 調整選擇機率；N=1800 時，六份候選中沒有 1800-token 回答。解析解、數值解與條件同段說明。

## 固定版本的官方程式

Repo cmu-l3/l1，固定 commit 294b0b19bdd8aa1938ea4c5d7b1a408afbcf9408，日期 2025-03-18T17:54:34Z。

已完整讀取：
- README 103 行；
- main_ppo 216 行；
- deepscaler_dataset 184 行；
- main_generation 246 行；
- math_reward 259 行。

訓練傳入的是 response attention mask 中的有效長度，包含最終答案、排除 padding。Exact 函式等價於 c−|N−n|/3000；Max 函式有效 alpha=.001。原論文 Exact 設定 .0003；本篇共同 alpha=.001 的比較算例另行明定。

由 AST 只取官方 get_delta_score_exact/get_delta_score_max 兩個純函式，6 種長度×2 個正誤×2 函式，共 24 個對照全過。沒有啟動模型或外部 grader。

腳本 .qa/check-reasoning-efficiency-official-length.py；輸出 experiments/output/reasoning-efficiency/official-length-functions.json。原 process 94895305a8464fdcac8e0ae1648fe9e1，exit 0、cursor 3014、輸出已全部讀完。

## 可重跑實驗與顯示片段

主程式 experiments/reasoning_efficiency_examples.py，395 行，SHA b15425de35005a03188df03031d2029d2033bf0cb9edd7485188604485dac417。

主輸出 experiments/output/reasoning-efficiency/results.json，1860 行，SHA d323b6374c7a14da7bec01113868147589701fe6777a76751432901400657105。

8 群與 41 checks 全部通過。六組固定回答模型各更新 8000 次，共 54 筆保存 checkpoint，所有欄位與軌跡已讀。原執行 process 6c99866710884dd4b9362e2711c11433，exit 0、cursor 332，原輸出已讀完。結果的三次分組讀取與 cursor 已存 checkpoint。

展示的 3 段 Python 另行從 HTML 抽出實跑：硬幣草稿、可改參數的 Exact/Max、最短正解與預算配置。全部 exit 0，輸出與正文相符；三條站內深連結也確認目標 anchor 存在。原 process 37cecc8c7fcb47d38cc06274baa141a0，cursor 2743，完整輸出已讀。報告 .qa/reasoning-efficiency-snippets-20261110.json。

初版 render 對草稿 c9d2634a…：84 式 KaTeX、72 引用、16 圖、HTML 公式保留全部通過；公式檔與講義 SHA 記在 .qa/reasoning-efficiency-render-check-20261110.json。process 9261d5cf94464807a6e2bd304b70faf2，exit 0、cursor 568、輸出已讀完。

## 完成交叉覆核與正式化

Root 完整讀取最初 26 節、16 題，接著核對最終 8 節與第 14 題的文字差異。最終文字將題型混合與預算分配都明寫為假設數字，用六份候選回答解釋可選範圍，並把五樣本方法的連結精準定位至 PDF 第 4 頁。

覆核檔：sources/notes/root-reasoning-efficiency-peer-20261110.md，SHA e14bc3484c1e3e072cddf5860c3635c60a459c3634cbef8239e5e1f2b1330433。實際範圍含 22 頁採用的第一手論文、8 原幀（158/250/376/576/623/944/1008/1066）、3 實算圖、L1 第4與7頁及 Pruner 第5頁的實圖。

Root 另以標準 Python 獨立列舉與公式完成 420 項核算，包含全部 54 筆保存更新紀錄和官方 24 個函式數值。證據 .qa/root-reasoning-efficiency-numerical-peer-20261110.json，SHA 7392dfddab6610dc1471558845c07c2d9ae3323734e0eaf68f7630916c8e535e。程序 53279dc7334044d7b2e2fd7158701c42，exit 0、cursor 763、輸出已讀完。

現行 helper SHA 08716fafb0ccce1ea9929c54c400602e33ea9e7caf1e59fa7c7a5eea4a4e42ac；相對原 b154 版，正規化換行後只有第 373–374 行的兩個圖標籤改為 Assumed success probability / Assumed success curves for this example。數值設定和運算相同。新預算圖 SHA 49fabcfef84a0a731007caafb9d60171b728ad398165e5ea42d78aab70711f9c，author 與 root 均重新實際開圖。

續接時另觀察既有程序 a38961c1f4ab4b0b926c9ad5ae3b5279 已 exit 0、cursor 332、輸出讀完；保存結果仍等於原 d323b637… 全 SHA。數值覆核採同一份結果。

正式稿只將通過的草稿 status 改成 ready。正式 render 為 83 式、72 引用、16 圖、13 原幀，HTML 公式保留與 KaTeX 全過。程序 ff9cedb51e75416eb1a1d7ff891ddcb7，exit 0、cursor 574、輸出已讀完；報告仍為 .qa/reasoning-efficiency-render-check-20261110.json。三段展示程式與原已執行版本完全相同，artifact 檢查逐字比對。

全部來源、原幀與輸出 hashes 收於 sources/notes/reasoning-efficiency-artifacts-20261110.json；影片 complete 與課程整合分別由本篇 production/handoff 交接。桌機與手機 UI 由 root 接續整合。

正式檔後續統一為 CRLF；與最初正式檔只有換行格式差異，JSON 語義完全相同。保留已覆核草稿 .qa/reasoning-efficiency-approved-draft-30533.json（SHA 30533a60182fef368fae63487e95957a02a895c7f48bd0c9e4aebf9f808aad88），artifact 同時核對正式稿與現行 draft 除 status 外均相等。
