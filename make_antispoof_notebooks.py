from pathlib import Path
from pprint import pformat
import json

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
P='20261123-conference-asr-separation-full'


def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]}


for mode in ['default','custom']:
    config=json.loads((LAB/'antispoof'/f'inputs-{mode}.json').read_text())
    cells=[md('# 語音反偽造防禦：從每格輸入梯度算到交替訓練\n\n'+('預設版' if mode=='default' else '改參數版')+'先用九格特徵把PGD跑完，接著把三種濾波、濾波後的梯度，以及clean/adv混合訓練接起來。最後保留原論文的全部20個準確率，逐層計算VGG的尺寸與成本。修改下一格CONFIG後選Run All，所有步驟表和四張圖都會更新。\n\n[原論文全文，arXiv v1](../sources/papers/'+P+'-asv-defense-icassp2020.pdf) · [完整方程](../assets/labs/conference_asr_separation_2020/antispoof-equations.md)')]
    cells += [code("from pathlib import Path\nimport sys,json\nfrom IPython.display import HTML,Image,display\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'assets/labs/conference_asr_separation_2020/antispoof.py').is_file())\nLAB=ROOT/'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0,str(LAB))\nfrom antispoof import calculate\nfrom antispoof_display import make_worked\nfrom antispoof_plots import make_plots\ndisplay(HTML('<style>.table-scroll{overflow-x:auto;max-width:100%;margin:1rem 0}.table-scroll table{border-collapse:collapse;font-variant-numeric:tabular-nums}.table-scroll th,.table-scroll td{border:1px solid #ccd5dc;padding:.45rem .6rem;white-space:nowrap}.table-scroll th{background:#eef3f5}h4{margin-top:1.8rem}</style>'))\n")]
    cells += [md('## 參數格\n\n標籤0=spoof、1=bona fide，p指向類別1。D01與D03最小化指定目標的BCE；投影始終以原始輸入為中心。D02採valid視窗；D03採edge replication，會把完整S與81個梯度貢獻列出來。D04每輪重新生成PGD輸入，再以原真實標籤更新四個參數；ρ決定clean/adv平均loss的權重。\n\nD05保存原表數值，comparison_reference可以改成adversarial、median、mean、gaussian或normal。D06固定原表的特徵層尺寸，可改FC寬度、bias開關及每參數儲存bytes。這些輸入都會直接進入下面的計算。')]
    cells += [code('MODE='+repr(mode)+'\nCONFIG='+pformat(config,width=100,sort_dicts=False)+'\n')]
    cells += [code("RESULTS=calculate(CONFIG)\nworked={row['group']:row for row in make_worked(CONFIG,RESULTS)}\nresult_path=LAB/'antispoof'/('results-notebook-'+MODE+'.json')\nresult_path.write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')\nprint('完成：',', '.join(RESULTS))\n")]
    titles=[('D01','九格PGD：方向與投影'),('D02','九個完整視窗與三種濾波'),('D03','把濾波接進輸入梯度'),('D04','內層找輸入，外層改參數'),('D05','二十個原表值與比較基準'),('D06','VGG逐層尺寸、參數與MAC')]
    for key,title in titles:cells += [md('## '+key+'：'+title),code("row=worked['"+key+"']\ndisplay(HTML(row['prompt']+row['answer']))\n")]
    cells += [md('## 把整條計算過程畫出來\n\n第一張追PGD的機率、目標CE與投影範圍；第二張把同一矩陣經過三種濾波的結果並排；第三張比較原分類器和包含濾波的計算管線；第四張追完每次外層更新的loss與四個參數。各圖的完整數值都在前面的表格。'),code("plot_paths=make_plots(CONFIG,RESULTS,LAB/'antispoof'/'figures'/MODE)\nfor path in plot_paths:display(Image(filename=str(path)))\n")]
    for i,cell in enumerate(cells):cell['id']=f'antispoof-{mode}-{i:02d}'
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}},'cells':cells}
    name='adversarial-spoofing-defense-2020'+('-custom' if mode=='custom' else '')+'.ipynb'
    (ROOT/'notebooks'/name).write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
    print(name,sum(c['cell_type']=='code' for c in cells))
