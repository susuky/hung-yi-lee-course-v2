# 預訓練與對齊：root 全文複核

- 日期：2026-11-10 UTC
- 固定草稿：`.qa/pretrain-alignment-draft.json`
- SHA-256：`66fafdbf7f80a5f2e2173da21b7f02641e8413c734152d7025ea9e3c06f8d7a3`
- 結論：35 節、16 題及全部解答已逐一讀完，通過。原有 7 個 section anchors 均保留。正式化可僅改 status 為 ready。

## 本文與原片

作者已讀 Ozos6M1JtIE 的 2,199 段作者繁中字幕與官方 62 頁投影片，逐張查看 63 張候選原幀，採 40 張。root 親自查看七張原尺寸畫面：590、1268、2274、2471、3928、4443、4716 秒，核對 COIG 表格、NIFT 續文事實變化、人物資料單版本與多版本的課堂示意、SliCK early-stop/convergence、ROT 各位移結果與 C4 頻率、MLP 激發圖。

三張實算圖 compute-allocation.png、coverage-accuracy.png、eos-length.png 已親自看過，數值與座標吻合。每張原幀保留圖說與原片時間點。40 幀加 3 實算圖共 43 張，本文能從輸入、目標、算式、具體例子走到實驗判讀。

## 原始文獻交叉核對

本輪 root 直接讀取以下範圍，核對正文使用的設定與分母：

- COIG-CQIA 2403.18058v2：前四頁的資料流程及第 5 頁 Table 2、第 12 頁 Appendix A.1。Qwen2-7B base／Zhihu／Ruozhiba 的 53.7／63.7／83.5 與人工指出陷阱後 GPT-4 反覆產生答案吻合。
- NIFT 2409.00096v1 第 4 頁 Table 1：Llama 3 8B 的五列模型／adapter 配置逐欄吻合。最後列 MT-Bench +.35、OLL −6.77 個百分點，兩項結果均留下。
- Response Tuning 2410.02465v2 第 3–5 頁：RT 去除 user 問題、保留 assistant 與 response loss；805 題人評的 97/2、91/6 及核心能力 59.87／56.24／54.05 均核對。
- Unlocking the Potential of LLMs 2312.01552v1 第 2–3 頁：沿 aligned 已生成前綴查 base rank，與自由生成的量測各有明確定義。
- Implicit Alignment 2409.14254v1 第 10 頁 Table 4，以及第 4–5 頁 length-controlled 定義：2.4%→24.4%、開發集手調與五個 IT seed 平均相符。
- Physics 3.1 2309.14316v3 第 4、8–10、15 頁：single 指單一傳記版本且反覆曝光；Figure 3 的 9.7→96.6、multi2/multi5、permutation，以及 Figure 8 的 4.4→86.8、10.0→76.3 與 celebrity/minority 切分吻合。原片反向提問示意與論文姓名→屬性方向已在圖說交代。
- SliCK 2405.05904v3 第 6、8 頁 Tables 2/3：MaybeKnown 與 Unknown 的 early-stop/convergence 數字、58.7% coverage 與 61.8% answered accuracy 符合原表。
- Chinchilla 2203.15556v1 第 5–6 頁：三種擬合途徑與經驗式。本文 A、B、α、β>0，N/D/C 正規化單位及推導條件完整。
- Mechanistic Understanding 2401.01967v1 第 3、5–7 頁：toxicity .453→.208、MLP/value/residual 的變化、式 (3) 與 §5.3 已對照。對精確 GELU，正數縮放不移動正激發集合邊界，本文以中性二 token 例子修正該集合敘述。

以上為 root 親讀的範圍；其他論文由作者的逐篇閱讀記錄列明。來源深連結的六處頁碼調整已逐項比較；最後的正規化單位補句也已重讀。

## 程式與數值

完整閱讀 `experiments/pretrain_alignment_examples.py` 277 行，SHA `0212885aaa217984affab9c62799c395222e3749144af4d51c5a20bea4689b32`；完整閱讀 `experiments/output/pretrain-alignment/results.json` 1,470 行，SHA `0a79ecfa7c56eea1c73260b349222255b0a607d8b085555cabf30c3a1b7bc778`。九組結果與 23 項檢查全部吻合。

1. 六位置 mask：四個有效目標含 EOS，mean=.7007798774、all-token mean=.7303844413，問題位置直接 logits 梯度為零；跨位置參數梯度由下一篇實際計算圖說明。
2. 20-token 分岔：共同前綴 rank1=19/20，自由生成相同位置=0/20，第一步 TV=.02；同 argmax 的另一組分布 TV=.3。
3. 固定 EOS 機率 .02/.2：平均內容長度 49/4，cap20 平均 16.28720938/3.95388314；尾端機率 .66760797/.0115292，logit 偏置 log(12.25)。
4. 正規化 C=600、ND=100，最適 N=20、D=5，loss=1.89442719；四倍預算得到 40/10，部署粗估欄位另保留 2NQ。
5. 100-token 已驗證資料選材枚舉得到 B1+C1+D1，三種題型；最長兩題使用 190 tokens 且只有一種題型。
6. 固定 iid 成功率的 160 次零成功機率、單側 95% 上界 .0185491 均正確；原 SliCK 的十組不同前綴另外說明。
7. 全體題目中的答對／答錯／拒答為 .362766/.224234/.413；錯答成本損益兩平 .1944494253，成本 .5 時效益 .250649 對 .145。
8. 固定 value=(2,−1)，GELU(1)=.8413447461、GELU(−.5)=−.1542687694，P(A)=.9258096276/.3863203011；Γ(ck)=Γ(k) 的 c>0 條件正確。
9. 來源算術的 86.9pp、NIFT +.35/−6.77pp、46.3/(46.3+28.3)、71.7% non-loss 與 LIMA 名目 11.25M token 曝光均正確。

已讀獨立 math peer `sources/notes/math-cross-pretrain-alignment-20261110.md`（SHA `6f6ddde21ba0a4bde632cde9f15fba2abbc3dcecca2a7ec3b20cc040ccffd4c2`），110 項另一份推導通過。這批附檔提供可重算數值，沒有宣稱訓練大型語言模型。

## 渲染

已讀 `.qa/pretrain-alignment-render-check-20261110.json`，SHA `17892da639103c8ed61ba5d21d7886ab4176599541d3ea6882e872a0413cd3a0`：對固定草稿實際渲染 122 式、檢查 166 個本機引用、43 張圖與 HTML 數學保留，全數通過。16 題的答案位置、條件與解釋已逐一核對。

沒有未解決內容項目；正式檔、來源合併與桌面／手機閱讀另在本輪整合記錄中驗證。
