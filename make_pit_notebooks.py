from pathlib import Path
from pprint import pformat
import json

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
P='20261123-conference-asr-separation-full'
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]}

for mode in ['default','custom']:
    config=json.loads((LAB/'cascaded_pit'/f'inputs-{mode}.json').read_text())
    cells=[md('# PIT 的配對與三階段訓練，一步一步算完\n\n'+('預設版' if mode=='default' else '改參數版')+'從兩個輸出通道的配對開始，列出全部候選與梯度，再把投影分數、受限聚類、標籤切換接起來。最後實際跑完18個參數的三階段小網路，與相同更新預算的連續PIT比較。\n\n[原論文全文](../sources/papers/'+P+'-pit-icassp2020.pdf) · [完整計算定義](../assets/labs/conference_asr_separation_2020/cascaded-pit-equations.md)\n\n改下一個參數格的CONFIG後選Run All，六組表格和四張圖會一起更新。每個詳細訓練步驟可以展開，查看所有前向值、18個梯度及四筆資料的貢獻。')]
    cells += [code("from pathlib import Path\nimport sys,json\nfrom IPython.display import HTML,Image,display\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'assets/labs/conference_asr_separation_2020/cascaded_pit.py').is_file())\nLAB=ROOT/'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0,str(LAB))\nfrom cascaded_pit import run\nfrom cascaded_pit_display import make_worked\nfrom cascaded_pit_plots import make_plots\ndisplay(HTML('<style>.table-scroll{overflow-x:auto;max-width:100%;margin:1rem 0}.table-scroll table{border-collapse:collapse;font-variant-numeric:tabular-nums}.table-scroll th,.table-scroll td{border:1px solid #ccd5dc;padding:.45rem .6rem;white-space:nowrap}.table-scroll th{background:#eef3f5}h4{margin-top:1.8rem}details{margin:1rem 0}summary{cursor:pointer;font-weight:600}</style>'))\n")]
    cells += [md('## 參數格\n\nP01每列是一個輸出或來源，loss取所有座標的MSE；P02直接使用已是零平均的四格訊號，完整計算投影分數；P03的active_masks明列能量平均時保留的格，embedding_pairs則進受限二群聚類。P04把相鄰輪與固定參考分開計數。\n\nP05每句兩來源、各兩格，混合輸入逐格相加。initial_A用於第一階段與連續PIT基準；initial_B只用於第二階段重設。第一段第label_snapshot_step次更新後保存標籤，第二段固定配對，第三段接續權重恢復PIT。兩套流程使用相同的總更新數。\n\nP06保存兩張原表，reference_row控制差值基準。原圖的17.56/17.23對應L=40。所有索引從0開始；MSE配對依12位小數成本鍵、再依索引順序處理同分。')]
    cells += [code('MODE='+repr(mode)+'\nCONFIG='+pformat(config,width=100,sort_dicts=False)+'\n')]
    cells += [code("RESULTS=run(CONFIG)\nworked={row['group']:row for row in make_worked(CONFIG,RESULTS)}\nresult_path=LAB/'cascaded_pit'/('results-notebook-'+MODE+'.json')\nresult_path.write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')\nprint('完成：',', '.join(RESULTS))\n")]
    for key,title in [('P01','全部配對與每格梯度'),('P02','投影分數、SDRi與縮放'),('P03','能量與受限聚類'),('P04','切換數與loss分支'),('P05','18參數完整訓練'),('P06','原表所有列與差值')]:
        cells += [md('## '+key+'：'+title),code("row=worked['"+key+"']\ndisplay(HTML(row['prompt']+row['answer']))\n")]
    cells += [md('## 把計算畫出來\n\n四圖分別連回配對成本、波形投影、兩種標籤差異和實際訓練。曲線保留第二階段重設後的起點；相同更新數的連續PIT也完整畫出。原論文的SDRi結果在P06，這裡的小網路以四筆資料的MSE追蹤每一步。'),code("plot_paths=make_plots(CONFIG,RESULTS,LAB/'cascaded_pit'/'figures'/MODE)\nfor path in plot_paths:display(Image(filename=str(path)))\n")]
    for i,cell in enumerate(cells):cell['id']=f'pit-{mode}-{i:02d}'
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}},'cells':cells}
    name='interrupted-cascaded-pit-2020'+('-custom' if mode=='custom' else '')+'.ipynb'
    (ROOT/'notebooks'/name).write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
    print(name,sum(c['cell_type']=='code' for c in cells))
