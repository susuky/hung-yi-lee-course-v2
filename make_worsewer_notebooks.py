from pathlib import Path
from pprint import pformat
import json

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
P='20261123-conference-asr-separation-full'
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]}
for mode in ['default','custom']:
    config=json.loads((LAB/'worsewer'/f'inputs-{mode}.json').read_text())
    cells=[md('# WER 變差，翻譯為什麼反而更好？\n\n'+('預設版' if mode=='default' else '改參數版')+'把六組計算從輸入一路展開。W01 的預設句子取自原片，其餘向量與句子是明列初值的教學例。先修改參數格，再選 Run All；每一題會重算完整表格，最後畫四張圖。\n\n[ACL 2020 原論文](../sources/papers/'+P+'-worse-wer-bleu-acl2020.pdf) · [BLEU 原始定義](../sources/papers/'+P+'-bleu-acl2002.pdf) · [Procrustes／CSLS](../sources/papers/'+P+'-muse-iclr2018.pdf)')]
    cells += [code("from pathlib import Path\nimport sys, json\nfrom IPython.display import HTML, Image, display\n\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'assets/labs/conference_asr_separation_2020/worsewer.py').is_file())\nLAB = ROOT / 'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0, str(LAB))\nfrom worsewer import calculate\nfrom worsewer_display import worked_html, notebook_style\nfrom worsewer_plots import make_plots\ndisplay(HTML(notebook_style()))\n")]
    cells += [md('## 參數格\n\n所有數值都在這一格。索引從 0 開始。W03 只更新投影頭 A、b；W05 同時更新 H、S、q、W、b；固定詞向量保持原值。W06 的近鄰與最終排名先把分數取到小數點後 12 位，再按原索引穩定處理同分，完整原始分數另列。')]
    cells += [code('MODE = '+repr(mode)+'\nCONFIG = '+pformat(config,width=100,sort_dicts=False)+'\n')]
    cells += [code("RESULTS = calculate(CONFIG)\nresult_path = LAB / 'worsewer' / ('results-notebook-' + MODE + '.json')\nresult_path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')\nprint('已完成：', ', '.join(RESULTS))\n")]
    for group,title in [('W01','逐字對齊'),('W02','BLEU 的每一個 n-gram'),('W03','CD 與 CS 的完整更新'),('W04','溫度與向量長度'),('W05','雙 attention 的梯度'),('W06','詞向量對齊與 CSLS')]:
        cells += [md('## '+group+'：'+title),code("display(HTML(worked_html('"+group+"', CONFIG, RESULTS)))\n")]
    cells += [md('## 看看方向、機率與梯度\n\n第一張追蹤同一個向量經 CD／CS 更新後的方向；第二張固定 cosine 比較溫度；第三張把兩條來源狀態梯度拆開再相加；第四張畫出 Procrustes 對齊。圖片旁的結果都可以回到前面的表逐格核對。'),
              code("plot_paths = make_plots(CONFIG, RESULTS, LAB / 'worsewer' / 'figures' / MODE)\nfor path in plot_paths:\n    display(Image(filename=str(path)))\n")]
    for index,cell in enumerate(cells):cell['id']=f'worsewer-{mode}-{index:02d}'
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}},'cells':cells}
    dest=ROOT/'notebooks'/('worse-wer-better-bleu-2020'+('-custom' if mode=='custom' else '')+'.ipynb');dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dest.name,len([c for c in cells if c['cell_type']=='code']))
