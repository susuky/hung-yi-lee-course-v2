# GPT-3 官方補充：來源與閱讀紀錄

## 成品與來源

- 講義草稿：`sources/notes/20261114-gpt3-supplement.lesson.json`，26 節、34 題。
- 原片：`sources/video/DOG1L9lvsDY.mp4`，29:57.15，480×360。
- 官方投影片：`sources/pdf/dlhlp2020-gpt3-v6.pdf`，23 頁；文字：`sources/text/dlhlp2020-gpt3-v6.json`。
- ASR：`sources/transcripts/DOG1L9lvsDY.asr.json`，faster-whisper medium、CUDA float16，61 cues。
- 補聽轉錄：`sources/notes/20261114-gpt3-asr-spot-review.json`，15:55–16:50、21:00–21:40，合計 95 秒，以既有 medium unbatched 模型重讀。
- 教材採用原幀 19 張、官方投影片原圖 2 張、實算圖 2 張，共 23 張正文圖片。
- Notebook：`notebooks/20261114-gpt3-supplement.ipynb`；程式：`experiments/20261114_gpt3_supplement.py`；結果：`experiments/output/gpt3-supplement-2020/results.json`。

## 全片閱讀範圍

全部 61 cues 已依序讀完：0–21（00:00–10:41.38）、22–43（10:41.38–21:34.80）、44–60（21:34.80–29:57.15）。開頭、結尾與中間沒有跳過。新 ASR 已去掉原先造成重複語詞的 initial prompt；失敗嘗試仍保留在 `sources/notes/20261114-gpt3-initial-asr-with-prompt.json`。

兩個需再核對的段落：

1. 16:06 的原 ASR cue 過短，另轉錄 15:55–16:50。實際討論 Gigamuru、screeg 的造句與玩具劍情境；詞名依投影片及 GPT-3 Figure 3.16 校正。
2. 21:28 附近原 ASR 把 dirty data 也寫成「看不到」。21:00–21:40 的補轉錄確認其意思為訓練時看到；正文採原論文重疊偵測的操作定義，不把 clean 說成絕對未接觸過任何相關文字。

## 影片主題與正文對應

| 來源範圍 | 正文 |
| --- | --- |
| 00:00–03:56 | 模型規模、175B 與容量；省略不影響機制的網路成本笑談 |
| 03:56–09:14 | 預訓練／微調、zero／one／few-shot、in-context learning |
| 09:14–12:59 | 42 任務概觀、TriviaQA、SuperGLUE |
| 12:59–16:50 | 新聞文體與辨識、新詞造句 |
| 16:50–20:07 | 算術、ANLI、課堂對 NLI 的推測 |
| 20:07–22:33 | 訓練與測試重疊、clean 子集與相對差 |
| 22:33–27:30 | TuringAdvice 任務、需求反轉、2020 v1 比較表 |
| 27:30–29:57 | Image GPT、raster order、前綴與多種接續 |

官方投影片第 15 頁的字串去雜訊曲線列為「官方投影片補充」，沒有配上未核對的原片秒數。影片的連續影像補全保留 28:10、28:25、28:45 三個狀態。

## 論文核對

- `self-supervised-gpt3.pdf`：§2.1 參數、架構與 2,048 context；§2.4 few-shot 資料、候選 likelihood／長度正規化；§3.2 三組問答表；§3.7–3.8 SuperGLUE 與 ANLI；§3.9 新聞、新詞、算術；§4 clean 分析。閱讀範圍為上述相關段落全文及圖表。
- SuperGLUE Figure 3.8 的 GPT-3 曲線是 dev set；Table 3.8 的 71.8、BERT-Large 69.0 是 test set。
- 新聞辨識約 52% 是人類評審分辨人寫／模型生成的正確率，排除「不知道」回答。短文約 200 個英文詞，prompt 放三篇示範新聞。
- ANLI 的弱點是原實驗觀察；「矛盾句子在自然文字中較少」在正文歸給李宏毅提出的可能原因。
- `gpt3-supplement-turing-advice-v1.pdf`：2020 v1 第 1–2 頁與課堂比較圖。沿用該版本的 T5-11B 9%、第二高票 Reddit 回答 40%。
- `gpt3-supplement-image-gpt.pdf`：第 1–4 頁，核對 image-trained GPT-2 式模型、raster order、512 色色盤、32²×3 降為 32²。

## 圖片檢視

37 張候選保存於 `sources/frames/DOG1L9lvsDY.json`。先看語意接觸表，再逐張原尺寸檢查以下 19 張採用原幀：

270、300、345、540、600、695、730、855、920、1070、1140、1340、1415、1535、1605、1665、1690、1705、1725 秒。

23 頁官方投影片文字與逐頁接觸表都已讀；正文引用的第 3、15 頁另看 1280×960 原圖。兩張實算圖也已原尺寸打開，標籤與曲線／格子沒有重疊截斷。原片文字密集結果圖提供清晰投影片入口；表格數值另寫入正文。

## 教學實驗

10 個 code cells 使用現有 .venv 執行，逐 cell 共用 namespace，保存真實 execution_count 與 stdout。三規則例使用本篇的 Bayesian 教學模型，原論文數字另列來源。

實驗包含容量、context 預算、序列 likelihood、三規則 posterior、開發集挑 K 與獨立測試、macro／micro 平均、clean 相對差、raster order。posterior 與 raster 圖由實際結果產生。

獨立 peer 指出初版三候選首 token 機率總和超過 1；已改成 A=[0.30]、B=[0.40,0.90]、C=[0.30,0.95,0.95]，並明講首 token 互異。正文、題目、程式與 Notebook 一起更新，修正後再次順序執行10個code cells，exit 0。B整段機率0.36；C為0.27075、每token幾何平均0.6469283078195303。最新執行結果以 `.qa/20261114-gpt3-notebook-execution.json` 和 Notebook cell 輸出為準。

## 格式與整合

使用 modern-web-guidance 的 `responsive-table` 與 `html`。表格以 caption、thead、scope 表達關係；外層可鍵盤捲動（`tabindex="0"`、region 與名稱）。所有 img 都有原生 width／height，首圖不 lazy，其餘按需載入；alt 與圖說各自提供定位和解釋。

正式整合由 root 執行。建議先備：self-supervised、attention-basics；routes：speech、train-small-model；接在 self-supervised 後，可再接 few-shot-prompting-aacl2022。

官方課表 `ml2022-spring-t01-r008` 含 11 支來源，`dlhlp2020-spring-t01-r016-lecture` 含 QA1、QA2 與本片。QA1／QA2 沒有完成製作紀錄，兩個課表單元保留 partial。只有本片在 peer 與正式 UI 檢查通過後可標 complete。

目前已完成：全文來源、採用圖片檢視、草稿、實驗、Notebook。待 root：peer 結論核定、正式合併、catalog 註冊 PDF／ASR、route、strict build、手機與桌面檢查。
