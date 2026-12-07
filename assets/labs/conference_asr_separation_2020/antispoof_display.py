from html import escape


def f(x):
    if isinstance(x, bool): return '是' if x else '否'
    if isinstance(x, float): return format(x, '.10g')
    if isinstance(x, (list,tuple)): return '['+', '.join(f(v) for v in x)+']'
    return str(x)


def p(s):return '<p>'+s+'</p>'


def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(f(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def matrix(a,title='列'):
    return table([title]+list(range(len(a[0]))),[[i]+list(row) for i,row in enumerate(a)])


def coordinates(rows):
    names=list(rows)
    return table(['座標']+names,[[i]+[rows[n][i] for n in names] for i in range(len(rows[names[0]]))])


def score(s):
    return table(['logit','P(真人)','目標BCE','p−target','預測類別'],[[s['logit'],s['p_bonafide'],s['loss'],s['residual'],s['predicted_class']]])


def pgd_answer(r):
    h=p('初始預測：')+score(r['initial'])
    h+=coordinates({'有效w':r['effective_weight']})
    for row in r['trace']:
        h+='<h4>PGD第'+str(row['step'])+'步</h4>'
        h+=coordinates({'更新前x':row['before_x'],'輸入梯度':row['before']['input_gradient'],
                        'sign':row['sign'],'未投影候選':row['proposed'],'投影後x':row['after_x'],'δ':row['delta']})
        h+=p('本步 ‖δ‖∞='+f(row['linf'])+'；投影後預測：')+score(row['after'])
    h+=p('最後送進分類器的特徵：')+coordinates({'final x':r['final_x'],'分類器特徵':r['final_features']})
    return h


def batch_table(r,x,y):
    return table(['樣本','x','y','logit','P(真人)','BCE','∂w₀','∂w₁','∂w₂','∂b'],
                 [[i,x[i],y[i],s['logit'],s['p_bonafide'],s['loss']]+s['weight_gradient']+[s['bias_gradient']]
                  for i,s in enumerate(r['samples'])])


def make_worked(c,r):
    out=[]
    def add(group,title,sid,prompt,answer,pages):
        out.append({'group':group,'title':title,'section_id':sid,'prompt':prompt,'answer':answer,'pages':pages})

    a,b=c['D01'],r['D01']
    prompt=p('給定九格特徵、固定線性權重與bias。類別0是spoof、1是bona fide；p=sigmoid(wᵀx+b)，p≥0.5判為1。使用目標二元交叉熵 Lₜ=log(1+exp(z))−tz。求完整PGD每一步，再檢查同梯度的加號候選是否通過「loss下降才接受」。')
    prompt+=coordinates({'x₀':a['x'],'w':a['w']})+table(['b','target','ε','α','K'],[[a[k] for k in ['b','target','epsilon','alpha','steps']]])
    prompt+=p('以原始x₀為中心投影：xnext=clip(xk−α sign(∇Lₜ),x₀−ε,x₀+ε)。請列初始機率/CE、全部輸入梯度、候選與投影向量、擾動和最大絕對擾動。另一支路改用加號，並且只有候選CE嚴格下降才接受。')
    answer=p('∂Lₜ/∂z=p−t，所以每格輸入梯度是(p−t)wᵢ。先做下降方向，再逐格拉回原始輸入的範圍。')
    answer+=coordinates({'投影下界':b['projection_lower'],'投影上界':b['projection_upper']})+pgd_answer(b['targeted_descent'])
    answer+='<h4>加號候選與接受檢查</h4>'
    answer+=table(['步','當前x','候選x','原CE','候選CE','CE下降才接受'],[[s['step'],s['before_x'],s['plus_candidate'],s['before']['loss'],s['candidate']['loss'],s['accepted_if_loss_decreases']] for s in b['plus_with_decrease_test']])
    answer+=p('這條加號支路的最後輸入為 '+escape(f(b['plus_final_x']))+'。它直接展示目標定義如何決定更新符號：這裡降低目標CE，影片則把Diff寫成最大化。')
    add('D01','九格PGD：把方向與投影都算完','follow-all-four-projected-steps',prompt,answer,[2,3])

    a,b=c['D02'],r['D02']
    prompt=p('對下面5×5特徵矩陣做3×3 valid濾波，完整走完九個視窗。mean的九格權重均為1/9；Gaussian為[[1,2,1],[2,4,2],[1,2,1]]/16；median取遞增排序的第5格。列出每視窗的排序、加權項與三個結果，再組回三張3×3輸出。')+matrix(a['spectrogram'])
    answer=p('輸出[i,j]使用輸入[i:i+3,j:j+3]，因此第一個中心在輸入[1,1]，最後一個在[3,3]。本題沒有邊界補值。')
    for w in b['windows']:
        answer+='<h4>輸出['+str(w['output_row'])+','+str(w['output_col'])+']</h4>'+matrix(w['window'])
        answer+=p('排序：'+escape(f(w['sorted']))+'。')
        answer+=coordinates({'mean加權項':sum(w['weighted_terms']['mean'],[]),'Gaussian加權項':sum(w['weighted_terms']['gaussian'],[])})
        answer+=table(['mean','Gaussian','median'],[[w['values'][k] for k in ['mean','gaussian','median']]])
    for key,v in b['outputs'].items():answer+='<h4>'+key+'完整輸出</h4>'+matrix(v)
    add('D02','三種濾波：九個視窗逐一移過去','slide-the-window-over-the-whole-array',prompt,answer,[3])

    a,b=c['D03'],r['D03']
    prompt=p('把九格按row-major排成3×3，先做3×3 mean濾波，再接p=sigmoid(wᵀx_f+b)。邊界採edge replication：超出範圍的列、欄各自夾回最近格。目標CE與PGD定義同下：Lₜ=log(1+exp(z))−tz，xnext=clip(x−α sign(∇ₓLₜ),x₀−ε,x₀+ε)。')
    prompt+=coordinates({'x₀':a['x'],'w':a['w']})+table(['b','target','ε','α','K'],[[a[k] for k in ['b','target','epsilon','alpha','steps']]])
    prompt+=p('請寫出9×9濾波矩陣S、Sᵀw、最初Sᵀg的81個貢獻。分別對原分類器和整條S→分類器做PGD，列完兩條的每步，再把三種輸入（原始、base attack、filter-aware attack）放進兩種分類流程比較。')
    answer=p('每列S描述一個濾波輸出使用哪幾個原格。邊界重複會把同一個原格的權重累加。')+matrix(b['smoothing_matrix'])
    answer+=coordinates({'S列和':b['row_sums'],'Sᵀw':b['effective_weight'],
                         '對filtered的梯度':b['initial_gradient_wrt_filtered_features'],
                         '對x的梯度':b['initial_gradient_wrt_input']})
    answer+=p('下表第i列第j欄是S[j,i]×g_filtered[j]；橫列加總得到對xᵢ的梯度。')+matrix(b['chain_rule_contributions'],'輸入座標i')
    answer+='<h4>對原分類器產生攻擊</h4>'+pgd_answer(b['base_attack'])
    answer+='<h4>對完整濾波管線產生攻擊</h4>'+pgd_answer(b['filter_aware_attack'])
    answer+='<h4>最後在兩種流程上比較</h4>'
    for e in b['evaluations']:
        answer+='<h4>'+e['name']+'</h4>'+coordinates({'輸入x':e['x'],'濾波後Sx':e['filtered_x']})
        answer+=table(['流程','logit','P(真人)','目標CE','預測'],[[name,s['logit'],s['p_bonafide'],s['loss'],s['predicted_class']] for name,s in [('原分類器',e['unfiltered']),('濾波＋分類器',e['filtered'])]])
    answer+=p('這題把攻擊者已知的計算路徑改成完整管線，數值來自這個明訂的小模型；原論文的濾波比較使用攻擊者不知道濾波的設定。')
    add('D03','把濾波接進梯度：81項貢獻與兩條攻擊','compare-the-two-attack-paths',prompt,answer,[3,4])

    a,b=c['D04'],r['D04']
    prompt=p('用四筆三維輸入訓練p=sigmoid(wᵀx+b)，真實標籤0/1分別為spoof/bona fide。內層固定當前w,b，以target=1−y最小化目標BCE，使用投影sign下降；投影中心是各筆原始x。外層將本輪生成的x_adv固定，對原真實y最小化混合BCE：J=(1−ρ)mean L(clean,y)+ρ mean L(adv,y)，以普通GD更新w,b。')
    prompt+=table(['樣本','x₀','x₁','x₂','y'],[[i]+x+[a['y'][i]] for i,x in enumerate(a['x'])])
    prompt+=table(['初始w','初始b','ε','α','內層步','外層步','ρ','learning rate'],[[a[k] for k in ['w','b','epsilon','alpha','inner_steps','outer_steps','adversarial_weight','learning_rate']]])
    prompt+=p('列完每輪每筆PGD、clean/adv的逐筆四參數梯度、平均與總梯度、所有參數更新。在每輪更新後重算固定批次loss；最後用終點模型再生攻擊並列全部評估。')
    answer=p('單筆參數梯度為∂w=(p−y)x、∂b=p−y。先對四筆平均，再依ρ加權。內層使用攻擊目標，下面外層梯度使用原真實y。')
    for t in b['trace']:
        answer+='<h3>外層第'+str(t['step'])+'步</h3>'+p('當前w='+escape(f(t['before_w']))+'，b='+f(t['before_b'])+'。')
        for i,inner in enumerate(t['inner_attacks']):
            answer+='<h4>樣本'+str(i)+'：內層目標'+str(1-a['y'][i])+'</h4>'+pgd_answer(inner)
        answer+='<h4>外層clean逐筆計算</h4>'+batch_table(t['clean'],a['x'],a['y'])
        answer+='<h4>外層adversarial逐筆計算</h4>'+batch_table(t['adversarial'],t['adversarial_x'],a['y'])
        answer+=table(['項目','平均BCE','∂w₀','∂w₁','∂w₂','∂b'],[['clean',t['clean']['loss']]+t['clean']['weight_gradient']+[t['clean']['bias_gradient']],['adv',t['adversarial']['loss']]+t['adversarial']['weight_gradient']+[t['adversarial']['bias_gradient']],['混合',t['loss']]+t['weight_gradient']+[t['bias_gradient']]])
        answer+=table(['參數','更新前','總梯度','更新後'],[['w'+str(i),t['before_w'][i],t['weight_gradient'][i],t['after_w'][i]] for i in range(3)]+[['b',t['before_b'],t['bias_gradient'],t['after_b']]])
        answer+='<h4>更新後，先評估同一批固定輸入</h4>'+batch_table(t['after_clean'],a['x'],a['y'])+batch_table(t['after_fixed_adversarial'],t['adversarial_x'],a['y'])
        answer+=p('固定批次混合loss：'+f(t['loss'])+' → '+f(t['after_fixed_batch_loss'])+'。')
    answer+='<h3>最後模型重新產生攻擊</h3>'+p('w='+escape(f(b['final_w']))+'，b='+f(b['final_b'])+'。')
    for i,inner in enumerate(b['final_fresh_attacks']):answer+='<h4>樣本'+str(i)+'</h4>'+pgd_answer(inner)
    answer+='<h4>最終clean與fresh adversarial評估</h4>'+batch_table(b['final_clean'],a['x'],a['y'])+batch_table(b['final_fresh_adversarial'],[x['final_x'] for x in b['final_fresh_attacks']],a['y'])
    add('D04','找輸入、改參數：完整交替訓練','regenerate-attacks-after-each-update',prompt,answer,[3,4])

    a,b=c['D05'],r['D05']
    prompt=p('以下為原論文兩模型的全部accuracy%。對每列求對抗訓練前後的error%、提升百分點及相對錯誤率下降；再分別在訓練前/後，以 '+escape(a['comparison_reference'])+' 那列為比較基準，求百分點差與相對錯誤率下降。')
    for model,v in a['accuracy_percent'].items():prompt+='<h4>'+model+'</h4>'+table(['條件','訓練前accuracy%','訓練後accuracy%'],[[k]+v for k,v in v.items()])
    answer=p('error%=100−accuracy%。若accuracy從a提高到b，百分點差=b−a，相對錯誤率下降=(b−a)/(100−a)。下表的ratio以1表示100%；負值表示錯誤率增加。')
    for model in a['accuracy_percent']:
        rows=[x for x in b['rows'] if x['model']==model]
        answer+='<h4>'+model+'：對抗訓練前後</h4>'+table(['條件','before error%','after error%','training Δpp','relative error reduction'],[[x['condition'],x['before_error_percent'],x['after_error_percent'],x['training_change_pp'],x['training_relative_error_reduction']] for x in rows])
        answer+='<h4>'+model+'：相對'+escape(b['comparison_reference'])+'</h4>'+table(['條件','before Δpp','before error reduction','after Δpp','after error reduction'],[[x['condition'],x['before_vs_reference_pp'],x['before_vs_reference_relative_error_reduction'],x['after_vs_reference_pp'],x['after_vs_reference_relative_error_reduction']] for x in rows])
    answer+=p('原始normal的錯誤率很小，作相對變化的分母時會放大比值，因此讀表時把原始accuracy、百分點與ratio一起保留。Gaussian在對抗訓練後，相對同欄未濾波adversarial的accuracy下降；比較不同基準時，表格會清楚顯示改用哪個分母。')
    add('D05','二十個原表數字：把比較基準寫清楚','percentage-points-and-error-reduction',prompt,answer,[4])

    a,b=c['D06'],r['D06']
    prompt=p('沿下表的特徵層尺寸計算Conv/FC參數與multiply-accumulate（MAC）。卷積kernel都是3×3；每個MaxPool是2×2。初始channel='+str(a['input_channels'])+'，include_bias='+str(a['include_bias'])+'。pooling不列可訓練參數。')
    prompt+=table(['層','類型','輸出尺寸'],[[x['name'],x['kind'],x['output_shape']] for x in b['feature_layers']])
    prompt+=p('Avgpool後攤平，FC輸出寬度依序為 '+escape(f(a['fc_widths']))+'；每參數 '+str(a['bytes_per_parameter'])+' bytes。請列各層weight、bias、總參數與MAC，再算總量、FC占比、參數儲存bytes及MiB。MAC只計Conv/FC的乘積累加。')
    answer=p('每個Conv權重=9CinCout，bias=Cout（若啟用），MAC=權重×輸出H×輸出W。每個FC權重=DinDout，bias=Dout，MAC=DinDout。')
    answer+=table(['層','Cin','輸出尺寸','輸出元素','weight','bias','參數','MAC'],[[x['name'],x['input_channels'],x['output_shape'],x['output_values'],x['weights'],x['biases'],x['parameters'],x['multiply_accumulates']] for x in b['feature_layers']])
    answer+=p('Flatten=512×7×7='+str(b['flatten'])+'。')
    answer+=table(['層','Din','Dout','weight','bias','參數','MAC'],[[x['name'],x['input'],x['output'],x['weights'],x['biases'],x['parameters'],x['multiply_accumulates']] for x in b['dense_layers']])
    answer+=table(['總量','值'],[[k,b[k]] for k in ['convolution_parameters','dense_parameters','parameters','dense_fraction','parameter_bytes','parameter_mib','multiply_accumulates']])
    answer+=p('這份表把模型權重的尺寸與儲存成本接起來。預設FC寬度來自原表；改參數版的較小FC是教學修改，可以直接看參數集中在哪一段。')
    add('D06','VGG逐層算：尺寸、參數與MAC','where-the-vgg-parameters-go',prompt,answer,[2])
    return out
