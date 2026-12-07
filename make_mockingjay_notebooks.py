from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
def md(x):return {'cell_type':'markdown','metadata':{},'source':x}
def code(x):return {'cell_type':'code','metadata':{},'source':x,'execution_count':None,'outputs':[]}
DESCRIPTIONS={
 'J01':('堆疊、三種破壞分支與舊程式的起點','把原始影格按 R 格串在一起，完整保留捨去的尾格。三份 policy_outcomes 用同一批指定位置，分別展示清零、替換與保持原樣。機率實驗從 N 格選 k 格，再以整句為單位抽 80/10/10 分支。legacy 表另把連續區間、重疊起點和計分遮罩逐位置列清楚。'),
 'J02':('注意力的全部前向與反向','兩個分支從相同的 22 個參數開始。bidirectional 可看四格；causal_control 的第 i 格只看 j≤i。選中列的輸入清零，乾淨 X 保持為重建目標。L1 對被選中的全部座標取平均；從 d_prediction 沿讀出、殘差、softmax、Q/K/V 回到輸入。每個參數都使用 θ_new=θ−ηg 更新一次。'),
 'J03':('兩種跨層混合參數化','三層表示固定。raw_weights 直接訓練 α；softmax_weights 從 a=ln(α) 開始訓練 a。兩者初始混合表示相同，BCE 為所有時間位置的平均。softmax 分支的梯度為 α_l(u_l−Σ_rα_ru_r)，所以同一 learning rate 下更新路徑會分開。d_layers 是數學梯度，encoder 本例維持固定。'),
 'J04':('預訓練後的三條訓練路徑','上下文 X 經 h=tanh(XW+b)，再以 hD+c 重建固定 target。selected 指定計入 L1 的列。完成全部預訓練更新後，把 W、b 複製給 frozen 和 fine_tune；第三路 from_initial_encoder 使用預訓練前的 W、b。三路共用相同新 head 初值、標籤、BCE 平均與更新次數。每次更新的全部參數、梯度和 after_loss 都列出；frozen 的 applied_gradients 明列 encoder 更新量為零。'),
 'J05':('形狀、參數、MAC 與 learning rate','一層 encoder 參數為 4H²+2HF+9H+F。另加輸入投影 RD_inH+H 及輸入 LayerNorm 的 2H。矩陣乘法每層 MAC 為 4nH²+2n²H+2nHF，再乘層數。學習率用明定的連續分段直線：warmup 到 peak，再線性降至最後一步的零。'),
 'J06':('所有原表值與低資源比較','original 保留原論文的六條 phone 曲線、FT500 單點、Table 2 和原片一位小數表。difference_pp=a−baseline；relative_error_reduction=(a−baseline)/(100−baseline)，後者以比例輸出。custom 將 baseline 換成 APC，所有原始研究數值保持原樣。')}
PLOTS=[
 ('attention','兩種可見性下的注意力','每一列加總為 1。causal 的右上三角為 0；雙向可把機率分給目前位置兩側。'),
 ('layer-mixture','一樣的起點，不同的混合更新','左邊是完整三層權重，右邊是更新前後 BCE。raw 與 softmax 的梯度座標不同。'),
 ('training','逐次更新的 loss','每個點都對應上方某次完整更新。左圖用聲學 L1，右圖用下游 BCE，各自保留自己的刻度。'),
 ('label-budgets','同預算與跨預算的讀法','左圖還原原論文 36 個音素 accuracy；右圖依目前選用的 baseline 畫同標註量差值。橫軸採對數刻度，標籤仍直接列小時。')]
def make(mode):
    cells=[md('# Mockingjay：從遮罩到下游微調\n\n'+('預設參數' if mode=='default' else '自訂參數')+'版。六組算例全部列出輸入、中間表示、梯度、每次更新及原圖數值。索引從 0 起算，一筆資料放一列，右乘權重；log 為自然對數。\n\n[原論文 PDF](../sources/papers/'+P+'-mockingjay-icassp2020.pdf) · [完整計算約定](../assets/labs/conference_asr_separation_2020/mockingjay-equations.md) · [圖文講義](../index.html#/lesson/mockingjay-2020)\n\n在參數格修改 CONFIG，再執行全部儲存格。J02 可改遮罩位置、投影和步長；J03 可改三層表示與混合權重；J04 可改兩個目標、encoder 初值與訓練輪數。J06 的 original 是來源原表，改比較方式時調整 baseline。'),
      code("from pathlib import Path\nimport json, sys\nfrom IPython.display import display, HTML, Image\nROOT = Path.cwd()\nif ROOT.name == 'notebooks':\n    ROOT = ROOT.parent\nLAB = ROOT / 'assets/labs/conference_asr_separation_2020'\nsys.path.insert(0, str(LAB))\nfrom mockingjay import calculate\nfrom mockingjay_display import render_tree, STYLE\nimport mockingjay_plots as plots\nDATA = LAB / 'mockingjay'\ndisplay(HTML('<style>'+STYLE+'</style>'))"),
      md('## 可改參數\n\n輸入檔包含全部初值，後面各題會完整顯示。請維持矩陣形狀一致；J01 的選中位置與替換位置使用堆疊後索引，legacy_starts 使用舊程式的區間起點。'),
      code("MODE = "+repr(mode)+"\nCONFIG = json.loads((DATA / f'inputs-{MODE}.json').read_text(encoding='utf-8'))\n# 可直接改，例如 CONFIG['J02']['eta'] = 0.03\n# 或 CONFIG['J04']['downstream_steps'] = 10\nprint('本次設定：', MODE, '；六組完整輸入會逐題顯示。')"),
      code("RESULTS = calculate(CONFIG)\nprint('六組計算完成：', ', '.join(RESULTS))")]
    for key,(title,desc) in DESCRIPTIONS.items():
        cells += [md('## '+key+' · '+title+'\n\n'+desc),
          code("display(HTML(render_tree(CONFIG["+repr(key)+"], '"+key+" 全部輸入')))\ndisplay(HTML(render_tree(RESULTS["+repr(key)+"], '"+key+" 全部中間值與結果')))")]
    for name,title,desc in PLOTS:
        fn={'layer-mixture':'mixture','label-budgets':'budgets'}.get(name,name)
        cells += [md('## '+title+'\n\n'+desc),
          code("figure = plots."+fn+"(CONFIG, RESULTS, DATA / 'figures' / MODE / '"+name+".png')\ndisplay(Image(filename=str(figure)))")]
    cells += [md('## 保存這次的完整數值\n\nnotebook-results 檔與本次輸出相同。已保存的 results-default/custom 是原有參數的完整參照。'),
      code("out = DATA / f'notebook-results-{MODE}.json'\nout.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2)+'\\n', encoding='utf-8')\nprint('完整結果：', out.relative_to(ROOT))")]
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'mockingjay':{'mode':mode,'groups':list(DESCRIPTIONS)}},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(nb['cells']):c['id']='mockingjay-'+mode+'-'+str(i)
    path=ROOT/'notebooks'/('mockingjay-2020'+('-custom' if mode=='custom' else '')+'.ipynb')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return path
if __name__=='__main__':
    for mode in ['default','custom']:print(make(mode))
