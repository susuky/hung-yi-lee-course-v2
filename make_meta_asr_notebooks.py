from pathlib import Path
from pprint import pformat
import json

ROOT=Path(__file__).resolve().parent;P='20261123-conference-asr-separation-full'
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]}
for mode in ['default','custom']:
    config=json.loads((LAB/'meta_asr'/f'inputs-{mode}.json').read_text())
    cells=[md('# 從 CTC 到兩層更新，完整跑一次 MetaASR\n\n'+('預設版' if mode=='default' else '改參數版')+'：先列出所有 CTC 對齊，再算 MAML／FOMAML 的梯度，接著把共享 encoder 與語言輸出頭的兩條反向路徑拆開。每個 checkpoint 都真的重新做目標適應，最後逐格比較原片與論文的 84 個 CER。\n\n[原論文全文](../sources/papers/'+P+'-meta-asr-icassp2020.pdf) · [完整方程](../assets/labs/conference_asr_separation_2020/meta-asr-equations.md)\n\n修改下面 CONFIG 後執行 Run All，六組完整表格與四張圖會一起更新。表格保留每個中間步驟，可橫捲與展開。')]
    cells+=[code("from pathlib import Path\nimport sys,json\nfrom IPython.display import HTML,Image,display\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'assets/labs/conference_asr_separation_2020/meta_asr.py').is_file())\nLAB=ROOT/'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0,str(LAB))\nfrom meta_asr import calculate\nfrom meta_asr_display import make_worked\nfrom meta_asr_plots import make_plots\ndisplay(HTML('<style>.table-scroll{overflow-x:auto;max-width:100%;margin:1rem 0}.table-scroll table{border-collapse:collapse;font-variant-numeric:tabular-nums}.table-scroll th,.table-scroll td{border:1px solid #ccd5dc;padding:.45rem .6rem;white-space:nowrap}.table-scroll th{background:#eef3f5}h4{margin-top:1.8rem}details{margin:1rem 0}summary{cursor:pointer;font-weight:600}</style>'))\n")]
    cells+=[md('## 參數格\n\nM01 的 0 是 blank，collapse 先合併相鄰重複再移除 blank。M02／M04 每個二維任務各有 support/query 中心與 Hessian；Hessian 保持對稱正定。\n\nM03 的共享 encoder 是 `[u0,u1,b]`，各語言 head 是 `[a,c]`。每次 inner 更新五個參數，outer 只改共享三個；再次適應時，局部 head 從這裡給定的初值起跑。Support 與 query 的所有輸入、標籤都列在 CONFIG。\n\nM04 每個 checkpoint 都獨立重新適應目標；M05 明列 dev/test 錯誤數與 reference 字數，`selection` 選 macro 或 micro。M06 的三張原表保持各自版本，可改比較基準與觀察語言。表格以十位有效數字呈現，JSON 保存計算值。')]
    cells+=[code('MODE='+repr(mode)+'\nCONFIG='+pformat(config,width=100,sort_dicts=False)+'\n')]
    cells+=[code("RESULTS=calculate(CONFIG)\nworked={row['group']:row for row in make_worked(CONFIG,RESULTS)}\nresult_path=LAB/'meta_asr'/('results-notebook-'+MODE+'.json')\nresult_path.write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')\nprint('完成：',', '.join(RESULTS))\n")]
    for key,title in [('M01','CTC所有路徑、occupancy與CER'),('M02','三種更新及最優起點'),('M03','五參數模型的完整Hessian與兩路梯度'),('M04','每個checkpoint重新適應'),('M05','四語言交叉驗證與CER加權'),('M06','三份原表逐格比較')]:
        cells+=[md('## '+key+'：'+title),code("row=worked['"+key+"']\ndisplay(HTML(row['prompt']+row['answer']))\n")]
    cells+=[md('## 把步驟與結果畫出來\n\nCTC 圖對照模型機率與條件 occupancy；梯度圖把 encoder 經 encoder／head 的路徑並列；checkpoint 圖同時顯示來源 loss 與目標適應後 loss。最後三排圖保留原片／v1 FLP／v1 LLP 的全部原始結果。'),code("plot_paths=make_plots(CONFIG,RESULTS,LAB/'meta_asr'/'figures'/MODE)\nfor path in plot_paths:display(Image(filename=str(path)))\n")]
    for i,cell in enumerate(cells):cell['id']=f'meta-asr-{mode}-{i:02d}'
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}},'cells':cells}
    path=ROOT/'notebooks'/('meta-learning-low-resource-asr-2020'+('-custom' if mode=='custom' else '')+'.ipynb')
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(path.name,len([c for c in cells if c['cell_type']=='code']))
