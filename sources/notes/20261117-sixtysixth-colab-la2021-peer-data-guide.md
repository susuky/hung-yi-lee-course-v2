# 第 66 篇：Colab 操作講義互審資料

BASE：20261117-sixtysixth-colab-la2021  
lesson：colab-linear-algebra-tutorial-2021  
author：/root/resume_orthogonal_basis53

## 已穩定的來源與執行資料

- 原片：18qCQFxa-3k，1160.277914 秒、1280×654。
- 來源交接：sources/notes/20261117-sixtysixth-colab-la2021-source-prep.json/.md。
- 作者原尺寸選圖：sources/notes/20261117-sixtysixth-colab-la2021-author-selected-frames.json，34 張；已複製到 assets/frames/18qCQFxa-3k。
- Core：experiments/colab_tutorial2021.py。
- 主結果：experiments/output/colab-linear-algebra-tutorial-2021/main/results.json。
- 原主程序：98291073f2d64756825c33cca30f3294，作者親讀 actual exit 0。
- 10 組案例、88 個實際 IPython cells。資料是 source / stdout / result / error / Out keys / facts，沒有另造數值陣列。
- 核心使用真實 IPython InteractiveShell、Git Bash 與 Python 子程序。Windows 路徑在各案例的資料夾下；對應 Colab /content 的路徑另列。
- 官方 Notebook 28 cells、16 code；15 格已依序執行，Drive 授權格保留手動步驟。複製檔案使用自製 JSON 練習檔，路徑替換逐格記於 cases.official.facts.cell_mapping。
- Core 的 run() 後來增加每次 Shell 的 command / exit_code，主原程序已在此修正前完成；原 main 沒有補寫未觀察的 exit code。後續 Notebook 與變參數執行會直接留下。

## Packet

頂層 cases 是物件。每組：
- params：實際使用參數。
- cells：每個真正執行格的 execution_count、source、stdout、stderr、result、result_type、error、out_keys。
- shell_commands：新版執行時另列 command 和 exit_code。
- facts：下列教學步驟的觀察值。
- notebook_file 另有 fresh_session，記錄新 IPython session 的 NameError 與重新執行結果。

案例：
1. python_basics：Hello、0–9、三個 greeting、Circle 面積。
2. history：表達式、print、show_three/return_three、In/Out 類型與快取。
3. execution_order：a=10,b=20；只改 source 仍 10/20；執行 a=3 得 3/20；重跑 b 得 3/6。
4. errors：NameError 和 FileNotFoundError 的具體修正。
5. shell_paths：!cd 子程序與 %cd、%pwd、!pwd、複製/改名/刪除。
6. scripts：原始 print(j)、加入第二個 print、只留第二個 print、重跑寫檔格的結果。
7. magics：%%writefile、%%capture、建立/移除自己的練習檔與空目錄。
8. notebook_file：真實計算後保留輸出，再改 source、存讀 ipynb；新 session 重新執行。
9. workflow：CSV 讀入、平方、寫出、讀回另一資料夾的 rows。
10. official：官方原 Notebook 的 15 個可本機執行 cells。

## 原幀細節

- 316 / 360 / 380 秒處於執行或編輯中，選圖已改到 320 / 364 / 372。
- 452 秒程式已改成 print Hello，但舊輸出仍為 3；Out[6]*5 仍得到 15。
- 652 秒 !cd 後 Notebook 仍在 /content；668 秒改用 cd 並執行後位於 sample_data。
- 1124 秒 demo.py 同時有 print(j) 和 print(j+1)，因此完整輸出是 0,1,1,2,2,3,3,4,4,5。自練例「只留 print(j+1)」另外得到 1–5。
- 目前 Drive 掛載寫 Google 授權步驟；2021 複製授權碼畫面不作現行指令。

Notebook、題目與圖的路徑會在各自真正執行完成後補入本指南。

## 已執行的操作 Notebook

- 正式：notebooks/colab-linear-algebra-tutorial-2021.ipynb。
- Spec：.qa/20261117-sixtysixth-colab-la2021-notebook-spec.json（41 cells、19 code、16 controls、27 editable fields）。
- 生成／執行：.qa/20261117-sixtysixth-colab-la2021-notebook-build-execute.py；修改組旗標 --variant modified。
- 預設原程序 50be666936634833adcf05e8d5fb3ff9 actual exit 0。
- 全部參數修改原程序 65aaa91473d44cf28857524dc5d4cbd6 actual exit 0。
- 保存 packet：experiments/output/colab-linear-algebra-tutorial-2021/notebook-default/observations.json 與 notebook-modified/observations.json。
- text/run：sources/notes/20261117-sixtysixth-colab-la2021-notebook-default-text.json / -notebook-default-run.json；modified 同命名。
- cells[].source 是可直接執行的實際內容；初始化只加操作紀錄及 Windows Git Bash 接口，沒有嵌入全部 core。
- 每次 Shell 呼叫留下 command、cwd、exit_code。writefile 控制的結果在 workflow.result.note_text。
- 改目錄、檔名會影響後續格；互審可整份換參數依序跑，或在同一 kernel 帶著前置格執行。
- In/Out 索引採 len(In)-1，反映目前真正執行的輸入；本機 kernel 的 execution_count 已先前移，首次發現後已修正再完整執行。
- 這篇操作教學採文字、真實輸出、表格與34張影片原幀，Notebook 沒有另生計算圖。

## 完整成品

- sources/notes/20261117-sixtysixth-colab-la2021-lesson.json：42正文＋4練習節。
- 同BASE-practice.json：24全解；-mc.json：12選擇題；-practice-sections.json：完整刊出解答。
- practice/results.json：17組、25實際IPython cells，原27c0fbbb5b764ac893bbc58ee09a36b2 actual0。
- author-structure-qa.json：46節、34圖、49可聚焦code blocks、3 KaTeX式零錯。
- 已組裝原939efeb066914266ad528feff68b94b7 actual0。
- author-source-reading.json / author-source-review.json / author-native-review.json及handoff.json齊備。
- Root canonical peer status：passed。
