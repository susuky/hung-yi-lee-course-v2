# HW7 微調實作：來源與閱讀紀錄

已完成講義：content/lessons/finetuning-workshop.json
35 節、26 題練習、39 張原片關鍵幀、4 張本機實驗圖。

## 讀過的來源

- 官方課程目錄：2025 Fall 的 HW7，outline id genai-ml2025-fall-t02-r011。
- 影片 DjjAteK1xeg：71:58.099，原始畫面 1920×1080。完整 CPU ASR 為 2,884 cues，從 0 秒到最後發話 4316.79 秒。
- ASR 實讀區段：0–399、400–799、800–1199、1200–1599、1600–1999、2000–2399、2400–2799、2800–2883；沒有漏段。ASR 的 SMT／gamma 等誤認依投影片與 Notebook 對回 SFT／Gemma。
- 官方 PDF：63 頁文字全部讀完；第 17 頁另外看原始圖，公式括號與 DPO 原論文式 7 對照。
- 官方 Notebook：93 格的程式、文字與已存文字輸出全部讀完。0–34 格初次輸出包含大型 base64 而被截斷，重新去除圖片編碼後完整重讀。35–65 與 66–92 格完整閱讀。唯一內嵌圖為 cell 1 的三段 Notebook 導覽，另解碼看過原尺寸。
- 真實訓練程式 experiments/finetuning_workshop.py 全文閱讀；SFT 四題前後生成、DPO 十題前後生成、全部十組監看配對，以及所有 run／metrics 都已讀取。

## 影片脈絡

| 時間 | 內容與講義處理 |
| --- | --- |
| 00:00–02:45 | 作業全貌與提交物；講義先分 SFT／DPO 兩個起點與輸出。 |
| 02:45–09:44 | 預訓練續寫、SFT、chat template；補進 teacher forcing 與具體 token mask。 |
| 09:44–14:02 | 資料、超參數、subsample；實算 5000→4772，發現預設最長優先的前 100 筆全長 511。 |
| 14:02–22:07 | DPO、初始 ln 2、偏好資料與四個作業問題；重排公式並用假設數字與真實豆花配對各算一次。 |
| 22:07–29:28 | LoRA、rank、alpha、參數量；明確統一 column-vector 乘法順序與形狀。 |
| 29:28–33:17 | 評分、結束 token、judge、baseline；保留歷史門檻並連到實際生成檢查。 |
| 33:17–39:07 | 資料量、steps、loss 與調參；補上有效 batch 與真實監看曲線。 |
| 39:07–45:07 | 記憶體、路徑、Colab、W&B；按 Notebook 可觀察的問題給出修正。 |
| 45:07–48:47 | Temperature／top-k／top-p／長度；用確切機率與 token 計算說明。 |
| 48:47–50:18 | 舊課期限與行政資訊；僅保留與重做作業有關的歷史對照。 |
| 50:18–58:04 | Colab 結構、Secrets、helper、模型與聊天；講義列出操作順序及聊天格修正。 |
| 58:04–64:07 | 篩選、subsample、LoRA、SFTConfig、保存；逐項對回現在保存的程式。 |
| 64:07–68:11 | 載回、生成、CSV、聊天；切片軸、raw response 與 answer 分開說明。 |
| 68:11–71:56.79 | DPO 重新載入 IT、標籤、訓練、前後輸出、JSON；保留完整流程。 |

## 影像實讀

初次掃描取 59 張候選，通讀後針對模板、公式、操作轉折再抽 16 張，共 75 張；10 張接觸表全部看過。最後採用的 39 張又逐張看原生 1920×1080 畫面，並核對圖說。完整採用與段落對照在：

sources/notes/catalog-finetuning-workshop-frame-review-20261111.json

另看四張新繪實驗圖與 Notebook 唯一內嵌圖片。圖中文字的 minus 缺字已改成字型支援的符號並重繪，所有圖的實際尺寸已填入 img 屬性。

## 來源差異與程式細節

- 正式 SFT 評估：影片早段投影片寫 100 題；現行 PDF 第 9 頁與 Notebook 的 genai-ml-2025-hw7-eval/short-50 為 50 題，影片後段也說 50。監看資料另外有 100 筆，屬於 smoltalk 資料集的 test split。
- 原片 LoRA 設定畫面 dropout=0；現在保存的 Notebook 為 0.05，圖說直接標明。
- DPO 投影片第 17 頁 β 後的內括號貼著綠框，原尺寸可辨識；講義用原論文式 7 重排為 β(gθ−gref)，沒有將投影片判為公式錯誤。
- LoRA 圖的資料流先 A 再 B；講義以 column vector 統一寫 BA，A 為 r×din、B 為 dout×r。
- top-p 圖的 12%+2.7% 為 14.7%，圖上約寫成 15%；講義說明精確 p=0.15 時要保留下一個候選。
- cell 26 的 len(input_ids) 取得 batch 軸；講義改成 shape[1]。
- cell 60 在 prompt 尚未賦值時使用 prompt.append；講義改為 messages.append。
- USE_WANDB=False 的 report_to 明寫 "none"；DPO 的 wandb.finish 也放進相同開關。
- eval_dataset 有傳入，但原 SFTConfig 未設定 eval_strategy；講義補上啟動評估的設定。
- MODEL_MAX_LENGTH=2048 僅進入 run_name，真正 SFT max_length=MAX_TOKEN_LENGTH=512。
- SAVE_TO_DRIVE 的 %mv 改變 adapter 位置，ADAPTER_PATH 應指新位置；完整模型載入開關是 LOAD_FROM_FULL_MODEL。
- trainer、model、merged_model 與前面建立的 peft_model 都可能保留權重引用，講義清理範例沿 Notebook 的實際變數列出。

## 兩次已完成的權重更新

### SFT

- SmolLM2-135M、CPU float32、2 threads、seed 42。
- 正式作業資料經小模型 tokenizer 篩選出 249 筆合條件資料，固定抽 64 訓練；另一 split 有 5 筆符合短序列條件，作監看。
- ChatML 模板，與官方 Gemma 模板在文中明確區分。
- LoRA q/k/v，r8／alpha32／dropout0.05，加聊天 token；646,848 個可訓練參數。
- 64 updates，microbatch2×accum2；訓練計時段 710.474 秒。
- 固定 12 筆訓練 loss 2.013653→1.164071；5 筆監看 1.990630→1.471867。已記錄的最低監看點在 step32：1.463996；只有 step64 adapter 保存。
- 四題生成主動收尾由 0/4→2/4；答案仍有重述題目、速度算錯、虛構 dict API 等問題，逐題列出。
- 手動 shifted CE 與模型 loss 同為 1.9334976673；adapter 重新載入後固定輸入 logits 最大差 0。

### DPO

- 起點與 reference 為本次小模型 SFT 權重；官方作業的 DPO 起點另是 Gemma 3 4B IT。
- 40 訓練配對、10 監看配對，每種食物 4＋1；支持比例 0.5。
- r8／alpha16／dropout0，q/k/v/o；beta0.03，LR2e-4，40 updates，microbatch1×accum4。
- 初始 loss 0.693147；最後完整訓練40組平均0.590731，監看10組平均0.657692。
- 曲線的訓練線固定只看10組，最後0.584500，圖說與全文已區分。
- 監看 mean margin2.611022，6/10相對margin為正，5/10目前chosen機率較大。
- 豆花真實配對：reference gap−6.640877，policy gap4.527542，relative margin11.168419，loss0.539588。
- 十題自由生成皆收尾，七題重複system，三題談其他食材；都未清楚給出指定香菜立場，沒有填寫課程平台分數。
- DPO 計時段310.242秒，adapter、配對 log probabilities 與生成前後結果都已保存。

## 手算與圖

experiments/finetuning_workshop_examples.py 讀取既有實驗結果繪圖；不做模型訓練。手算假設和真實訓練分開標示，涵蓋兩-token NLL、token加權平均、LoRA首步、參數量、DPO ln2／margin／梯度、temperature、top-k／top-p與steps。程式執行 exit0。

講義中的 Python 片段完成語法檢查；可獨立執行的字典合併與 DPO 數字例子實際執行結果相符。39張原始幀、4張圖的尺寸與本地連結已逐一核對，35個段落ID無重複，26題答案索引有效，53組數學分隔符成對。

介面整合與瀏覽器檢查由 root 續接；本代理未修改 catalog、index、routes、README 或 app.js。
