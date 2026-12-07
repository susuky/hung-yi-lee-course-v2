from pathlib import Path
from pprint import pformat
import json

ROOT = Path(__file__).resolve().parent
LAB = ROOT / 'assets/labs/conference_asr_separation_2020'
P = '20261123-conference-asr-separation-full'


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'source': s.splitlines(keepends=True),
            'execution_count': None, 'outputs': []}


for mode in ['default', 'custom']:
    config = json.loads((LAB / 'asr-embedding' / f'inputs-{mode}.json').read_text())
    cells = [md('# 用詞向量幫語音辨識：兩條輸出路徑一起算\n\n' +
                ('預設版' if mode == 'default' else '改參數版') +
                '從同一個 decoder 狀態出發，先把普通分類頭與向量投影頭各跑一次，再把全部梯度接回來。'
                '前兩題保留所有 29 個參數的初值、梯度與更新；後四題接著看機率融合、beam search、WER 與計算量。'
                '修改參數格後選 Run All，即可得到自己的完整表格與四張圖。\n\n'
                '[ICA​SSP 2020 原論文，arXiv v2](../sources/papers/' + P + '-asr-embedding-icassp2020.pdf) · '
                '[公式與輸入規則](../assets/labs/conference_asr_separation_2020/asr-embedding-equations.md)')]
    cells += [code("from pathlib import Path\nimport sys, json\nfrom IPython.display import HTML, Image, display\n\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'assets/labs/conference_asr_separation_2020/asr_embedding.py').is_file())\nLAB = ROOT / 'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0, str(LAB))\nfrom asr_embedding import calculate\nfrom asr_embedding_display import make_worked\nfrom asr_embedding_plots import make_plots\ndisplay(HTML('<style>.table-scroll{overflow-x:auto;max-width:100%;margin:1rem 0}.table-scroll table{border-collapse:collapse;font-variant-numeric:tabular-nums}.table-scroll th,.table-scroll td{border:1px solid #ccd5dc;padding:.45rem .6rem;white-space:nowrap}.table-scroll th{background:#eef3f5}h4{margin-top:1.8rem}.math{overflow-x:auto}</style>'))\n")]
    cells += [md('## 參數格\n\n向量採 n×1 直行，固定詞表 E 的每一橫列是一個詞向量。E01／E02 更新 W、b、B1、c1、B2、c2；h 與 E 固定，回傳 h 的梯度另列。中間 tanh 與寬度 Q 是這個完整小例的明訂設定。E03 的交點使用十進位輸入的精確有理數；E04 固定兩個 token、沒有 EOS。排序先取小數點後 12 位，再按原索引處理同分。\n\nE05 的 WER 是原論文 Table 1／2；改參數版換比較的兩列。E06 可以改 H、Q、D、V，查看可學參數、固定詞表與 dense MAC 如何改變。')]
    cells += [code('MODE = ' + repr(mode) + '\nCONFIG = ' + pformat(config, width=100, sort_dicts=False) + '\n')]
    cells += [code("RESULTS = calculate(CONFIG)\nworked = {row['group']: row for row in make_worked(CONFIG, RESULTS)}\nresult_path = LAB / 'asr-embedding' / ('results-notebook-' + MODE + '.json')\nresult_path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')\nprint('已完成：', ', '.join(RESULTS))\n")]
    titles = [('E01', '普通交叉熵與向量正則：全部 29 個參數'),
              ('E02', '融合機率：先分配責任，再把兩路梯度接回來'),
              ('E03', '哪個融合權重會讓最高分換人'),
              ('E04', '九條句子全部枚舉，追蹤 beam 刪掉的路'),
              ('E05', '百分點與相對錯誤減少'),
              ('E06', '可學參數、固定詞表與乘加次數')]
    for key, title in titles:
        cells += [md('## ' + key + '：' + title),
                  code("row = worked['" + key + "']\ndisplay(HTML(row['prompt'] + row['answer']))\n")]
    cells += [md('## 從圖上接起四個問題\n\n第一張同時看輸出機率與預測詞向量如何移動；第二張把傳回 h 的兩路梯度分開；第三張比較機率線性混合與加權 log 後再正規化；第四張把九條完整句分數與 beam 的實際選擇放在一起。表格保留各圖使用的完整數值。'),
              code("plot_paths = make_plots(CONFIG, RESULTS, LAB / 'asr-embedding' / 'figures' / MODE)\nfor path in plot_paths:\n    display(Image(filename=str(path)))\n")]
    for index, cell in enumerate(cells):
        cell['id'] = f'asr-embedding-{mode}-{index:02d}'
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python', 'version': '3'}}, 'cells': cells}
    dest = ROOT / 'notebooks' / ('asr-word-embedding-2020' + ('-custom' if mode == 'custom' else '') + '.ipynb')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(dest.name, sum(c['cell_type'] == 'code' for c in cells))
