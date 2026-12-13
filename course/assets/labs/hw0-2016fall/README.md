# 把資料讀進來，把結果交出去：2016 Fall HW0

先開 `lesson.html` 讀完整圖解，或直接開 `notebooks/20261121-ml2016fall-hw0.ipynb` 跟著算。包內有原片、三段完整語音文字、PIL 七頁指定補充、原資料與全部程式。講義有 51 節、30 張圖、13 題手算與 24 題選擇題。

## 安裝與執行

在解壓後的最外層資料夾執行：

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/20261121-ml2016fall-hw0.ipynb
```

選用已安裝這些套件的 Python kernel，再執行 Run All。實際製作環境為 Python 3.12.14、NumPy 2.5.4、Pillow 13.0.0、Matplotlib 3.11.2。Pillow 13 提供 Notebook 使用的 `get_flattened_data()`。

Notebook 會重新讀原資料、計算 13 組小例、產出全部 11 欄答案、旋轉原圖、實跑兩支 Python 命令列程式，並畫出七張圖。所有新輸出都放在 `assets/labs/hw0-2016fall/notebook-output/`。

## 先改這些參數

| 參數 | 預設 | 可以觀察什麼 |
|---|---|---|
| `COLUMN` | 3 | 改成 10，500 個值會排成 208 個 −1、292 個 +1。 |
| `PIXEL_X`、`PIXEL_Y` | 307、128 | 同時看 Pillow 的 (x,y)、NumPy 的 [row,column] 與轉後位置。 |
| `TEXT_LINE` | 一列含空白與 tab 的文字 | 改分隔空白，查看 split 與 float 的結果。 |
| `ROTATION_MATRIX` | None，使用 3×4 預設例 | 改成 `[[1,2,3],[4,5,6]]`，重畫兩軸翻轉。 |

改參數後從參數格往下執行。若直接編輯 `hw0_examples.py` 的 RGB、小表或其他例子，從「重新產生算例與原始答案」往下執行；該格會重新載入模組。七張圖由當次結果產生。

## 原題的兩個 Shell 入口

在 Bash 或 Git Bash 執行：

```bash
cd assets/labs/hw0-2016fall
chmod +x Q1.sh Q2.sh
./Q1.sh 3 ../../../sources/data/ml2016-hw0/hw0_data.dat
./Q2.sh ../../../sources/data/ml2016-hw0/Lena.png
```

Q1 收欄索引與資料路徑，在目前工作目錄寫出 `ans1.txt`；Q2 收圖片路徑，寫出 `ans2.png`。含空白的路徑用雙引號包住。

wrapper 預設呼叫 `python3`。若要指定另一個 Python，在 Bash 設定 `HW0_PYTHON`：

```bash
export HW0_PYTHON="/完整路徑/python"
bash Q1.sh 3 "../../../sources/data/ml2016-hw0/hw0_data.dat"
```

Windows 的 Git Bash 可使用像 `C:/Users/你的帳號/venv/Scripts/python.exe` 的路徑。程式的位置與輸入、輸出資料夾可以分開；答案仍留在呼叫時的工作目錄。

## 程式與結果的位置

| 路徑 | 內容 |
|---|---|
| `assets/labs/hw0-2016fall/q1.py`、`q2.py` | 兩題完整可執行主程式 |
| 同資料夾的 `Q1.sh`、`Q2.sh` | 原題規定的兩個入口 |
| `hw0_examples.py`、`results.json` | 13 組小算例及所有中間值 |
| `run_original.py`、`original-output/` | 原 500×11 資料、全部 11 欄答案與 512×512 旋轉結果 |
| `pil_walkthrough.py`、`pil-output/` | 原 PIL 第 5–6 頁讀寫 API 的實際結果與四個 PNG |
| `hw0_figures.py` | 從當次輸入與結果重畫七張圖 |
| `sources/data/ml2016-hw0/` | 原 DAT、PNG 與另一公開保存本 |
| `sources/video/9QCg5T6iIpM.mp4` | 958.380408 秒完整原片 |
| `sources/transcripts/9QCg5T6iIpM.openai-*.json` | OpenAI Audio API／gpt-transcribe 全片三段語音文字 |
| `sources/pdf/ml2016fall-hw0-pil-reference.pdf` | 原指定七頁 PIL 補充 |
| `sources/notes/20261121-ml2016fall-hw0-full-reading.md` | 原片、投影片、外連與現代 API 的實讀範圍 |

## 2016 原題與現在的練習

原課頁將這份 HW0 列於 2016/09/23。講義保留當時的 private repository、ML2016TA 協作者、表單、22:00 收件與加選流程，並標出各原畫面。現在可先在自己的電腦完成兩份輸出，再依 Git 章節練習版本操作。

完整原片包含主投影片的每一步；原主投影片短鏈 `0zXegC` 的取得紀錄另存。PIL 短鏈 `Lvvxh1` 已解回正式 Google Slides，PDF／PPTX 與三個指定外連的保存原文都在包內。
