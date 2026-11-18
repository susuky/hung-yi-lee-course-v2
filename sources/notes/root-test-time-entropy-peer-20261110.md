# Test-time entropy — Root 交叉審查

- 日期：2026-11-10。
- 結論：通過；完成最終三項小修後可將 status 改為 ready。
- 最終草稿：`.qa/test-time-entropy-draft.json`。
- 草稿 SHA-256：`6b2460b042e15824c277007c2c181edb8451c8f0acd29eb3137a08edd47fed99`。
- 範圍：20 節、12 題完整正文與解析；9 張原片幀、2 張實算圖、1 張原論文 Figure 2。

## 文字、數學與實作

Root 已全文閱讀 20 節與 12 題。四種完整答案的機率、entropy chain rule、score-function 與 direct 項、stop-gradient surrogate、獨立 leave-one-out baseline、EOS/PAD、固定及變動長度、beam 候選、CTC 路徑合併都逐段核對。首次 sigmoid 已補上 σ(s)=1/(1+exp(−s))，前置連到 backpropagation 與 seq2seq-training-decoding，來源說明採用原幀數已修為 9。

- helper：`experiments/test_time_entropy_examples.py`，236 行，全文已讀。
- 目前 helper SHA：`93271c1e0fb7248e1d079df2fadf1a1c7b5b81553baf2e0fa9477b7d402d06cc`。
- 執行版 SHA：`8a83ac5e2dbaac3c5d010c7b388e9432dfa0bc68eca06f6ac95b90316b4dec77`。兩版差異為第 225 行圖例文字；數學與結果產生邏輯相同，已由 math_lessons 獨立比對。
- 結果：`experiments/output/test-time-entropy/results.json`，860 行。
- 結果 SHA：`86ea9a5c905720e90e29ef0106edd8ad03c305295adcbc1d4e9eb8fdd40876b2`。
- 原執行 process：`71dda69f0bc940c1afd5f06347c01df6`，exit 0、輸出已讀盡。
- Root 已讀全部語義結果組、26 個更新狀態與 35 個檢查。
- math_lessons 獨立審查：`sources/notes/math-cross-test-time-entropy-20261110.md`，SHA `228527ee0818185adc73489609d01a65dc43ebd020777c65341c27e83fa38e11`；133 checks 通過。Root 已全文讀過該審查。

關鍵數值：初始完整答案機率為 .45/.05/.25/.25，H=1.202262；完整梯度為 [−.0920160517921,−.0988751059801,0]，局部 entropy 遺失第一項。完整更新 12 步後 H=.8872104051、P(A)=.75641465；只更新條件 entropy 時 P(A) 維持 .5。有限差分、Torch autograd、閉式解一致。獨立 LOO 的期望與方差、樣本自身 baseline 的縮放、9 種兩樣本變動長度組合、4 種 CTC path 合併都與文中定義相符。

正文把固定長度的精確公式與變動長度的 sampled token-normalized surrogate 按條件說明；自製 top-2 beam 小例子明列等權與無 baseline 的設定。品質反例的有效答案集合 B 是作者指定的檢查條件。optimizer 重建是實作建議，原論文的逐句參數 reset 另有來源。

## 原始來源與圖像

Root 直接查閱 `https://arxiv.org/html/2605.08186v1` 的 §3 chain rule／score／direct、§3.5 LOO 與 beam、§4.2–4.3 設定、§4 結果表、§5 Figure 2／Figure 3／Table 5。原論文 EM-tok 與 EM-tok-b 均含完整梯度，b 指 beam-search 候選；正文與原片表格旁已寫明。Figure 2 的 PG/ENT 成分消融、G=1 未採 LOO 時的變異，以及 Polish 這個 beam-only 較好案例均有處理。

Root 實際顯示並看過下列原尺寸圖片：
1. `assets/figures/test-time-entropy/four-answer-gradients.png`。
2. `assets/figures/test-time-entropy/entropy-and-answer-quality.png`。
3. `assets/frames/s06mSAGN4gM/frame-002545.webp`：原片少了 log，正文於圖旁給正確 score-function 形式。
4. `assets/frames/s06mSAGN4gM/frame-002680.webp`：三組 WER 表格數值、EM-tok／EM-tok-b 名稱與解說相符。
5. `assets/figures/test-time-entropy/paper-ablation-figure.webp`：原論文 Figure 2，三組資料的完整／PG／ENT 曲線及 G=1 變化與解說相符。

作者已完整閱讀原片上集 1713 段作者字幕與 62 頁 PDF，全文範圍由 self-improving-training 和本篇共同覆蓋。Root 本次來源覆核範圍為以上公式、設定、結果與五張圖；全 11 頁論文的完整閱讀證據由作者保存。官方 GitHub 程式此次未能取得，保持未讀狀態。

## 最後修訂與交付

Root 已比較最終草稿，只有三項小修：原幀計數 10→9、首次 sigmoid 定義、補上兩篇前置。正文其餘段落及習題保持已審版本。公式與本地引用的作者 scoped render 結果為 163 式、47 引用、12 圖，HTML 保留與 KaTeX 通過；正式稿、來源交接、全站建置與桌面／手機驗收分別接續處理。
