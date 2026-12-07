from pathlib import Path
import json, re, zipfile

ROOT=Path.cwd()
P='20261121-fall2017-gated-sequence-full'
OUT=ROOT/'experiments/output/fall2017-gated-attention'
notebook=ROOT/'notebooks/20261121-fall2017-gated-attention.ipynb'
reading=ROOT/f'sources/notes/{P}-reading.md'
readme=r'''# Gated RNN、Attention 與序列生成實作

這份資料夾包含完整 Notebook、三支實驗程式、已訓練模型、固定資料、逐題結果、七張圖，以及 Notebook／閱讀路線引用的 PDF。解壓後保留 experiments、notebooks、sources 三個資料夾的相對位置。

## 先看 Notebook

用 Jupyter 開啟 notebooks/20261121-fall2017-gated-attention.ipynb。62 格中有 31 格程式，已保存全部輸出與七張圖。由上到下執行，會重算 14 組機制算例，再載入 1,200 步模型，重新生成 200 筆 test 與 180 筆長序列。

程式需要 Python、NumPy、PyTorch、Matplotlib；Notebook 使用 IPython/Jupyter。原始執行環境記錄為 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4，CPU、float64、兩個執行緒。實際版本和訓練紀錄在 experiments/output/fall2017-gated-attention/training-run.json。

若從新的 Python 環境開始，可在解壓目錄執行：

    python -m pip install numpy torch matplotlib pillow jupyterlab
    python -m jupyterlab notebooks/20261121-fall2017-gated-attention.ipynb

## 直接跑程式

在解壓目錄執行：

    python experiments/fall2017_gated_attention.py --numerics
    python experiments/fall2017_gated_attention_training.py
    python experiments/fall2017_gated_attention_supplement.py

第一支重算 LSTM／GRU 梯度、attention、記憶、beam、REINFORCE。第二支重新建立固定資料，訓練 1,200 次更新，保存 best／last，再產生逐題結果。第三支重算官稿第 55 頁、漏字案例與 beam 改善案例的 attention。

Notebook 的 RUN_TRAINING 預設 False，會使用隨附模型。改成 True 時，重新訓練的產物寫入 experiments/output/fall2017-gated-attention/notebook-retrain，方便和原始結果一起看。

## 資料和結果

- reversal-data.json：四組互斥的來源序列；JSON target 保存反序數字，組 batch 時追加 EOS。
- training-config.json、training-history.json、training-run.json：模型、seed、最佳化與實際執行紀錄。
- reversal-best.pt、reversal-last.pt：兩份 checkpoint；這次最低 validation NLL 和最後一步都在 step 1200。
- training-results.json：兩份 checkpoint、四個 split 的逐題 greedy、attention 與評分；validation／test／long_test 另含 beam 4。
- numeric-results.json、supplemental-results.json：完整小矩陣、中間值、梯度、搜尋路徑與補充案例。

test 的 greedy 與 beam 4 都是 200/200。長度 8–10 的 greedy 為 130/180，beam 4 為 131/180；長度 10 是 20/60。Notebook 保留三個 0 漏掉一個的失敗，以及 beam 改回一個詞的成功例。

延長訓練時，另產生與固定長測試集互斥的 8–10 位訓練序列，再用同一批測試題配對比較。

## 來源

sources/notes/20261121-fall2017-gated-sequence-full-reading.md 是原課、四篇指定閱讀與補充論文的路線。來源 PDF 都保留原始內容；LAS 使用 16 頁作者預印本，頁碼與實驗數字均按該版本標示。Notebook 最後一格可直接開啟各 PDF。

完整圖解講義的課程 id：fall2017-gated-sequence-generation。
'''
readme_path=OUT/'README-standalone.md'
readme_path.write_text(readme,encoding='utf-8')
files={ROOT/'experiments/fall2017_gated_attention.py',ROOT/'experiments/fall2017_gated_attention_training.py',ROOT/'experiments/fall2017_gated_attention_supplement.py',notebook,reading}
files.update(x for x in OUT.iterdir() if x.is_file() and x.suffix in {'.json','.pt','.png'})
for suffix in ['notebook-run.json','notebook-checks.json']:
    files.add(ROOT/f'sources/notes/{P}-{suffix}')

def local_markdown_links(text,base):
    answer=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        target=target.split('#')[0]
        if not target or target.startswith(('http://','https://','mailto:')):continue
        resolved=(base/target).resolve()
        resolved.relative_to(ROOT.resolve())
        if not resolved.is_file():raise FileNotFoundError(resolved)
        answer.append(resolved)
    return answer
nb=json.loads(notebook.read_text('utf-8'))
for cell in nb['cells']:
    if cell['cell_type']=='markdown':files.update(local_markdown_links(''.join(cell['source']),notebook.parent))
files.update(local_markdown_links(reading.read_text('utf-8'),reading.parent))
files={x.resolve() for x in files}

dest=ROOT/'assets/labs/fall2017-gated-attention.zip'
dest.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.writestr('README.md',readme)
    for file in sorted(files):z.write(file,file.relative_to(ROOT.resolve()).as_posix())
with zipfile.ZipFile(dest) as z:entries=z.namelist()
required=['README.md','notebooks/20261121-fall2017-gated-attention.ipynb',
          'experiments/fall2017_gated_attention.py','experiments/fall2017_gated_attention_training.py',
          'experiments/fall2017_gated_attention_supplement.py',f'sources/notes/{P}-reading.md']
missing=[x for x in required if x not in entries]
if missing:raise RuntimeError(missing)
report=dict(path=dest.relative_to(ROOT).as_posix(),bytes=dest.stat().st_size,entries=entries,
            entry_count=len(entries),pdf_count=sum(x.endswith('.pdf') for x in entries),
            image_count=sum(x.endswith('.png') for x in entries),required_entries_present=True,
            notebook_local_links_included=True,reading_local_links_included=True)
(ROOT/f'sources/notes/{P}-zip-manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='entries'},ensure_ascii=False))
