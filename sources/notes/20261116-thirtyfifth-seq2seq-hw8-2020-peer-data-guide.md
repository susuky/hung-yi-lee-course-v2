# HW8 Seq2seq：獨立數值互審入口

BASE：20261116-thirtyfifth-seq2seq-hw8-2020
Lesson：seq2seq-hw8-2020

## 程式與資料

- 主程式：experiments/seq2seq_hw8_2020.py
- 解碼與獨立輸出：experiments/seq2seq_hw8_2020_decode.py
- 零更新算例：experiments/seq2seq_hw8_2020_mechanisms.py
- 作圖：experiments/seq2seq_hw8_2020_figures.py（讀保存結果）
- 原資料：sources/data/ml2020-hw8/cmn-eng/，published train 18,000、dev 500、test 2,636。
- 原碼：sources/assignments/ml2020-hw8/original.ipynb，60 cells / 26 code；所有 execution_count 為 null。
- 輸出根：experiments/output/seq2seq-hw8-2020/
- protocol.json、data-analysis.json、data.npz；主程序三個 process 記在 sources/notes/BASE-training-jobs.json（BASE 替換成本檔前綴）。

## 主實驗

6 routes × seeds 17 / 29 / 43，8 epochs，batch 128，每 epoch 141 次、每 fit 1,128 次，共 20,304 次 Adam 更新。保留原唯一 process，不重新訓練。

fixed_teacher、attention_teacher、attention_self、attention_linear、attention_exponential、attention_inverse。
attention 組初始化完全相同；fixed 組共用全部同名參數，decoder.weight_ih 取原 attention 輸入矩陣的 embedding 欄。
每 seed 共用 orders 及 uniforms。每個 decoder 時點一枚硬幣，整個 batch 共用，沿用原 Colab 的抽樣粒度。
一層雙向 GRU，每方向 hidden 32，embedding 32，decoder hidden 64；attention 是 previous hidden → additive score → context → GRUCell。
Adam lr .003 / betas .9,.999 / eps 1e-8 / no weight decay；clip_grad_norm_ max 1。
cross_entropy 對非 PAD 目標 token 平均，BOS 不作目標，EOS 有作目標。
來源 pack 真長度，attention mask 排除 PAD，來源包含 BOS/EOS。
主訓練固定 float32、Torch CPU 1 thread。

## 每組保存內容

目錄 {route}-s{seed}/：

- epoch-00.npz…epoch-08.npz：全部 state_dict（含初始）。
- tape.npz：orders (8,18000)、uniforms (1128,50)、teacher_probability (1128,)。
- first-update.npz：indices/x/source_lengths/y/uniforms，完整 logits / feedback_ids / attention、loss/raw_norm；每個參數的 before__/raw_grad__/clipped_grad__/after__/adam_m__/adam_v__。
- training.npz：steps 每列 [loss, raw_norm, clipping_coefficient, teacher_probability, reference_fed_eligible_count, eligible_count]，及最後 m__/v__。
- history.json：epoch 0–8 全部 dev 指標。
- dev-epoch-NN.npz：500 個完整 greedy predictions、逐句 BLEU、TF/free NLL、target counts、EOS/length、sequence log probability。
- selected.npz / final.npz：選定與最後完整權重。
- selected-validation.npz / selected-testing.npz / final-validation.npz / final-testing.npz：同上完整評估陣列。
- result.json：完成後才寫，含參數、更新數、嚴格最大 dev BLEU（平手留最早、含 epoch 0）與完整結果。

中間更新保存統計；完整梯度與 Adam 更新保存在第一步。可從這些檔案核對所有 epoch 權重推論、最終與 selected 評估、成對資料順序及選模。

## 評分與解碼條件

原作業 cut_token：UNK / digits / ASCII-leading token 保持完整；其餘中文 token 拆字。
參考答案先過原詞典，UNK 保留。主指標是每句 unigram BLEU 再平均，0–1；沒有乘 100。
每句 clipped unigram precision × exp(min(0,1−reference_length/candidate_length))；空輸出為 0。
另外保存 TF token-weighted CE、TF mean sentence CE、greedy-history mean sentence CE。
greedy 從 BOS 開始，不讀 reference 作輸入，計算固定 40 步；輸出文字在第一個 EOS 停。
free NLL 沿模型自生歷史對齊參考位置，EOS 後仍繼續計算。Reference 的 teacher-forced likelihood 另由 TF NLL 計算。
三 split 的最長 reference prediction 步數為 26 / 31 / 22，40 步涵蓋全部。

## Beam

固定 attention_teacher selected model，K=1,2,4,8；全 dev/test，僅依 dev 挑 K。
K 個總候選包含已完成序列；EOS 後分數不再扣，保存用重複 EOS padding。
raw log-probability sum，沒有 length normalization、沒有 PAD/BOS logit 禁止項。
beam/*.npz 保存每句全部 K 序列與分數、完成旗標、token length、首批前四個例子 的 parent/token/score trace。
beam JSON 另列 mapped-reference 與 raw-text-reference BLEU。
K=1 要對照 main greedy 的第一個 EOS 前序列。

## 零更新算例

mechanisms/mechanisms.json/.npz、padding-model.npz。
200 隨機句對 NLTK 3.10.4 評分比對；BLEU clipping/BP/語序/句平均與 corpus；有無 PAD mask；attention 手算梯度；packed / unpacked GRU 加七個 PAD；連續三 affine 合併；三 teacher probability 曲線；共享硬幣與逐例硬幣；完整機率分布的 beam 小例；BPE Algorithm 1 十次合併；原 Colab 56,407,517 參數拆層計數。

## Notebook 已完成

notebooks/20261116-seq2seq-hw8-2020.ipynb 已實際 exit 0：39 格、19 code、16 PNG、0 errors，執行約 274 秒。
Seed73，attention_teacher / attention_self；各自讀 training 前 6,000 句四輪、188 次更新，合計 376。
輸出：experiments/output/seq2seq-hw8-2020/notebook-seed73/。
每組有完整的 epoch00–04、首步、paired tape、selected/final dev/test；兩組皆選 epoch4。
主驗證500／test2636沿用原切分。
另有 attention-example.npz、beam-first50-dev.json/.npz、translation-cases.json、
cli-input/source.txt、predictions.txt、cli-run.json、finite-differences.json／data.npz、
selection-and-test.json、notebook-summary.json。
三個 float64 中央差分座標，epsilon=1e-5，最大絕對差8.285e-11。
CLI真的以沒有中文欄位的五句英文啟動子程序，輸出逐行對上保存greedy。

## 作者完成的分析

experiments/seq2seq_hw8_2020_analysis.py 僅讀固定結果與權重。
輸出 analysis/results.json 及 analysis/analysis-arrays.npz：
六路×三seed的全表／樣本標準差ddof1、實際teacher有效位置比例、
raw-reference BLEU、source長度2–6／7–10／11+的分組、
dev前3句固定譯文、三個row0生成歷史attention、row10的beam候選與完整搜尋trace。

Beam示例依固定條件取最早dev列：reference與兩候選無UNK，K8較短、模型分數較高、BLEU較低。
得到seed17 dev row10：we are going to leave tomorrow .。
K1為「我們 明天 要 去 哪裡 。」，K8為「我們 明天 回家 。」。
單句trace和原批次保存logp有數個1e-6的float32差，兩欄原值均保存。
另一組固定trace為dev row0的teacher／linear／self，使用各自selected權重。

結果圖 experiments/seq2seq_hw8_2020_result_figures.py 產生15–24；
正文採15–23，共9張，24的選模熱圖全部為epoch8，正文已用文字交代。
所有39張正文圖與16張NotebookPNG均已逐張原尺寸閱讀。
主模型18組20,304更新；Notebook2組376更新；總20組20,680更新。

## 作者稿與互審

權威稿 sources/notes/20261116-thirtyfifth-seq2seq-hw8-2020-lesson.json，8份part，64節（56正文＋8練習組）。
24互動題＋48開放題；39獨立圖（13原片、3官方頁、23實算）。
handoff、reading、selected-assets、native-review、author-qa、katex-check皆同BASE。
Root獨立主數值、24組完整beam與小實驗已通過；Transfer另核原來源與analysis。
正式整合由root處理。後續修稿從最新draft/part同步，所有訓練輸出保留。
