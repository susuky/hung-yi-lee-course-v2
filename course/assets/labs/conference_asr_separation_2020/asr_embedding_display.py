from html import escape
import json

PARAMS=['W','b','B1','c1','B2','c2']

def fmt(x):
    return format(float(x),'.10g') if isinstance(x,(int,float)) else str(x)

def p(s):return '<p>'+s+'</p>'
def h(s):return '<h4>'+escape(s)+'</h4>'
def math(s):return '<div class="math">\\['+escape(s)+'\\]</div>'

def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(fmt(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def matrix(x,name='列',rows=None,columns=None):
    if not isinstance(x[0],list):x=[x]
    return table([name]+(columns or [str(i) for i in range(len(x[0]))]),[[rows[i] if rows else i]+v for i,v in enumerate(x)])

def parameters(values,label):
    return ''.join(h(label+' '+name)+matrix(values[name],name) for name in PARAMS)

def head_prompt(cfg,fused):
    out=p('所有向量以n×1直行計算，詞表E每一橫列是一個固定向量。給定h、全部參數與正解後，先跑普通頭z＝Wh＋b、p＝softmax(z)，再跑u＝B1h＋c1、a＝tanh(u)、e＝B2a＋c2。')
    out+=matrix(cfg['h'],'h')+matrix(cfg['E'],'候選',['how','what','are','you'] if cfg['vocabulary']==['how','what','are','you'] else cfg['vocabulary'],['e₀','e₁'])
    out+=parameters(cfg['parameters'],'初值')
    keys=['target','lambda_reg','learning_rate']+(['lambda_f','tau'] if fused else [])
    out+=table(['設定','值'],[[k,(cfg['vocabulary'][cfg[k]]+'（索引'+str(cfg[k])+'）') if k=='target' else cfg[k]] for k in keys])
    if fused:
        out+=p('對每個候選算cᵥ＝cos(e,Eᵥ)，q＝softmax(c/τ)，m＝(1−λf)p＋λf q。最小化L＝−ln mᵧ＋λreg(1−cᵧ)。求兩個責任權重、全部29個參數梯度、傳回h的兩路梯度，並做一次普通SGD，再重算完整前向結果。')
    else:
        out+=p('最小化L＝−ln pᵧ＋λreg(1−cos(e,Eᵧ))。求全部cosine及其Jacobian、普通頭與向量頭的完整梯度、傳回h的兩路梯度，並做一次普通SGD，再重算完整前向結果。')
    out+=p('更新W、b、B1、c1、B2、c2；h、E與超參數固定。每個參數都以「舊值減學習率乘該參數梯度」更新。另列投影片LCE−λreg cosine的數值，對照與論文式的固定差額。')
    return out

def forward_tables(f,cfg,fused):
    out=matrix(f['logits'],'z')+matrix(f['p_phi'],'pφ',columns=cfg['vocabulary'])
    out+=matrix(f['u'],'u')+matrix(f['activation'],'tanh(u)')+matrix(f['embedding'],'e')
    out+=table(['長度','值'],[['‖e‖',f['embedding_norm']]]+[[f'‖E_{i}‖',v] for i,v in enumerate(f['fixed_embedding_norms'])])
    out+=table(['候選','cosine'],list(zip(cfg['vocabulary'],f['cosine'])))
    out+=matrix(f['cosine_jacobian'],'J列',cfg['vocabulary'],['∂c/∂e₀','∂c/∂e₁'])
    if fused:
        out+=matrix(f['cosine_logits'],'cosine/τ',columns=cfg['vocabulary'])
        out+=matrix(f['p_theta'],'pθ',columns=cfg['vocabulary'])+matrix(f['p_fused'],'融合m',columns=cfg['vocabulary'])
    out+=table(['量','值'],[['1−cᵧ',f['regularizer']],['負log正解機率',f['fused_ce'] if fused else f['ordinary_ce']],['總loss',f['fused_loss'] if fused else f['regularized_loss']]])
    return out

def head_answer(cfg,r,fused):
    out=h('1. 先把兩個頭的前向結果列完')+forward_tables(r['before'],cfg,fused)
    if fused:
        out+=h('2. 正解機率的兩個責任權重')
        out+=table(['分支','分子','分母mᵧ','責任權重'],[
            ['普通頭',(1-cfg['lambda_f'])*r['before']['p_phi'][cfg['target']],r['before']['p_fused'][cfg['target']],r['responsibility_phi']],
            ['向量頭',cfg['lambda_f']*r['before']['p_theta'][cfg['target']],r['before']['p_fused'][cfg['target']],r['responsibility_theta']]])
        out+=p('兩個責任權重加總為1。普通logits的交叉熵梯度乘rφ；cosine logits的交叉熵梯度乘rθ，再因c/τ而除以τ。')
    else:
        out+=h('2. 普通CE與向量正則各自回傳')
        out+=p('普通logits的梯度為p−onehot(y)。正則項對e的梯度為−λreg Jᵧ，其中Jᵧ同時計入cosine的內積與norm分母。')
    out+=matrix(r['grad_logits'],'g_z',columns=cfg['vocabulary'])
    if fused:out+=matrix(r['grad_cosine_ce'],'g_cosine CE',columns=cfg['vocabulary'])
    out+=matrix([r['grad_embedding_ce'],r['grad_embedding_regularizer'],r['grad_embedding_total']],
                '傳到e的梯度',['經向量頭的CE','向量正則','合計'],['e₀','e₁'])
    if not fused:out+=p('普通CE走W/b分支；這一版對e的CE梯度是0，所以表中第一列為0。')
    out+=h('3. 穿過第二層、tanh、第一層')
    out+=p('g_a＝B2ᵀg_e，g_u＝g_a⊙(1−a²)。B2與B1分別以g_e aᵀ、g_u hᵀ求外積；兩個bias直接接g_e與g_u。普通頭則以g_z hᵀ求W梯度，b梯度等於g_z。')
    out+=matrix(r['grad_activation'],'g_a')+matrix(r['grad_u'],'g_u')
    out+=matrix([r['grad_h_probability'],r['grad_h_embedding'],r['grad_h_total']],
                '傳回h',['Wᵀg_z','B1ᵀg_u','兩路合計'],['h₀','h₁'])
    out+=parameters(r['parameter_gradients'],'梯度')
    out+=h('4. 一次SGD：全部29個參數更新')
    out+=p('以下六張表列出每一格的新值。h與E維持題目給定值，再從頭計算z、u、a、e與各個機率。')
    out+=parameters(r['updated_parameters'],'更新後')
    out+=h('5. 用更新後參數重新做前向')+forward_tables(r['after'],cfg,fused)
    out+=table(['loss寫法','更新前','更新後'],[['論文CE＋λreg(1−cos)',r['loss_before'],r['loss_after']],['投影片CE−λreg cos',r['slide_loss_before'],r['slide_loss_after']],['兩式固定差額',r['paper_minus_slide_constant'],r['paper_minus_slide_constant']]])
    return out

def sweep_prompt(c):
    return p('下列兩個分布使用同一詞表。逐一計算各λf的線性機率混合m＝(1−λf)p＋λf q，以及softmax((1−λf)ln p＋λf ln q)。列出兩種預測、線性混合對正解的負log與對λf的導數。再求所有落在[0,1]的兩候選交點，確認哪些交點實際改變最高分候選。')+table(['分布']+c['vocabulary'],[['p']+c['p_phi'],['q']+c['p_theta']])+table(['設定','值'],[['正解',c['vocabulary'][c['target']]],['λf清單',', '.join(map(str,c['lambda_values']))]])+p('交點以題目十進位數字的精確有理數計算。輸出排名先取分數到小數點後12位；同分選原索引較小的字。')

def sweep_answer(c,r):
    out=h('1. 逐格做機率混合')+table(['λf']+c['vocabulary']+['預測','負log正解','dL/dλf'],[[x['lambda_f']]+x['probability_mixture']+[c['vocabulary'][x['prediction']],x['loss'],x['derivative_lambda']] for x in r['sweep']])
    out+=p('導數為−(qᵧ−pᵧ)/mᵧ；若q替正解分配的機率較高，增加λf會沿這個方向降低負log。')
    out+=h('2. 把log機率加權後再softmax')+table(['λf']+c['vocabulary']+['預測'],[[x['lambda_f']]+x['log_probability_mixture']+[c['vocabulary'][x['log_mixture_prediction']]] for x in r['sweep']])
    out+=p('這組表等於把pᵥ^(1−λf)qᵥ^λf正規化。每一列也加總為1，但中間權重的各格值與上一表不同。')
    out+=h('3. 解兩候選直線的交點')
    out+=p('令pᵢ＋λf(qᵢ−pᵢ)＝pⱼ＋λf(qⱼ−pⱼ)，把λf移到同一側即可求交點。下表同時列出該位置真正最高分的候選；某對直線交叉時，最高分可能仍由第三個字占據。')
    out+=table(['候選對','λf精確值','λf小數','最高分同分字','依規則選擇'],[[c['vocabulary'][x['i']]+' / '+c['vocabulary'][x['j']],x['lambda_fraction'],x['lambda_f'],', '.join(c['vocabulary'][i] for i in x['maximum_ties']),c['vocabulary'][x['selected']]] for x in r['pair_crossings']])
    out+=h('4. 逐區間確認最高分')+table(['左交點','右交點','檢查中點','最高分候選'],[[x['left'],x['right'],x['midpoint'],c['vocabulary'][x['prediction']]] for x in r['intervals']])
    return out

def beam_prompt(c):
    out=p('詞表為A、B、C，固定產生兩個token，不使用EOS。每步先算m＝(1−λf)pφ＋λf pθ，再累加log m＋μ log pLM。請列全部九條句子的分數，並逐輪執行指定beam寬度，與完整枚舉比較。')
    out+=table(['設定','值'],[['λf',c['lambda_f']],['LM權重μ',c['lm_weight']],['beam寬度',', '.join(map(str,c['beam_widths']))]])
    out+=h('第一步')+table(['分布']+c['vocabulary'],[[k,c['first'][k][0],c['first'][k][1],c['first'][k][2]] for k in ['p_phi','p_theta','p_lm']])
    for i,x in enumerate(c['second']):out+=h('前文 '+c['vocabulary'][i]+' 的第二步')+table(['分布']+c['vocabulary'],[[k]+x[k] for k in ['p_phi','p_theta','p_lm']])
    return out+p('全程使用自然對數。每次依round(log分數,12)降冪排序，同分採token索引的字典序；A、B、C索引依序為0、1、2。exp(總log分數)保留為原分數，不再正規化。')

def path_rows(paths,c):
    return [[' '.join(c['vocabulary'][i] for i in x['indices']),x['first_log_score'],x['second_log_score'],x['log_score'],x['exp_score']] for x in paths]

def beam_answer(c,r):
    out=h('1. 四個情境的融合分布與每步分數')
    for label,x in [('第一步',r['first'])]+[('前文'+c['vocabulary'][i],v) for i,v in enumerate(r['second'])]:
        out+=h(label)+table(['候選','pφ','pθ','m','pLM','log m＋μ log pLM'],[[c['vocabulary'][i],x['p_phi'][i],x['p_theta'][i],x['p_fused'][i],x['p_lm'][i],x['log_step_score'][i]] for i in range(3)])
    out+=h('2. 全部九條路徑')
    out+=table(['句子','ASR乘積','LM乘積','第1步log分','第2步log分','總log分','exp(總log分)'],[[' '.join(x['tokens']),x['asr_joint'],x['lm_joint'],x['first_log_score'],x['second_log_score'],x['log_score'],x['exp_score']] for x in r['all_paths']])
    out+=p('完整排序的第一名是 '+ ' '.join(r['exhaustive_ranking'][0]['tokens'])+'。接著看beam在中途保留了哪些prefix。')
    for b in r['beams']:
        out+=h('3. beam寬度 '+str(b['width']))
        kept={x['indices'][0] for x in b['first_kept']}
        out+=table(['第一步候選','log分','保留'],[[c['vocabulary'][x['indices'][0]],x['log_score'],'是' if x['indices'][0] in kept else '否'] for x in b['first_candidates']])
        out+=table(['已保留prefix的所有擴展','第1步','第2步','總log分','exp(總分)'],path_rows(b['second_candidates'],c))
        out+=p('第二步留下：'+ '、'.join(' '.join(c['vocabulary'][i] for i in x['indices']) for x in b['second_kept'])+'。最高分為 '+ ' '.join(c['vocabulary'][i] for i in b['winner'])+'；'+('與完整枚舉相同。' if b['equals_exhaustive'] else '完整枚舉的最佳句，其prefix已在第一輪被刪除。'))
    return out

def wer_prompt(c):
    out=p('以下WER全以百分比記。依每個設定指定的兩列，逐欄求絕對減少的百分點與相對錯誤減少百分比。保留正負號；負的「減少」表示候選WER增加。')
    for setting,label in [('high','高資源'),('low','低資源')]:
        x=c[setting];out+=h(label)+table(['方法']+x['columns'],[[k]+v for k,v in x['rows'].items()])+p('此題比較 '+x['baseline']+' → '+x['candidate']+'。')
    return out

def wer_answer(c,r):
    out=p('百分點差＝baseline WER−candidate WER；相對減少＝100×百分點差÷baseline WER。分母始終取該次比較的起點。')
    for setting,label in [('high','高資源'),('low','低資源')]:
        x=r[setting];f=x['comparisons'][0]
        out+=h(label+'：'+x['baseline']+' → '+x['candidate'])
        out+=p('以第一欄示範：'+fmt(f['baseline_wer'])+'−'+fmt(f['candidate_wer'])+'＝'+fmt(f['absolute_decrease_percentage_points'])+'個百分點；再除以'+fmt(f['baseline_wer'])+'乘100，得到'+fmt(f['relative_error_reduction_percent'])+'%。')
        out+=table(['欄位','起點WER%','候選WER%','減少百分點','相對減少%'],[[z['column'],z['baseline_wer'],z['candidate_wer'],z['absolute_decrease_percentage_points'],z['relative_error_reduction_percent']] for z in x['comparisons']])
    return out

def count_prompt(c):
    return p('普通輸出頭為V×H權重加V個bias。向量投影為H→Q→D，每層都有bias，中間用tanh；固定詞表為V×D。給定下表，求每個元件、普通頭、正則版與融合版的可學參數數量、固定詞表的儲存量，以及每token的dense乘加次數。')+table(['設定','值'],list(c.items()))+p('一組乘法加累加計為一次dense MAC；本題逐項計算矩陣乘向量與cosine分子的dot product。tanh、norm、softmax及向量加法依其名稱另外辨認。融合權重為固定超參數。MiB＝2²⁰ bytes；本題中間寬度Q是明訂的設計值。')

def count_answer(c,r):
    H,Q,D,V=(c[k] for k in ['hidden_size','projection_hidden','embedding_size','vocabulary_size'])
    formulas=[['普通頭權重',f'{V}×{H}',r['parts']['word_head_weights']],['普通頭bias',str(V),r['parts']['word_head_bias']],['投影第1層權重',f'{Q}×{H}',r['parts']['embedding_first_weights']],['投影第1層bias',str(Q),r['parts']['embedding_first_bias']],['投影第2層權重',f'{D}×{Q}',r['parts']['embedding_second_weights']],['投影第2層bias',str(D),r['parts']['embedding_second_bias']]]
    out=table(['元件','算式','參數數'],formulas)
    out+=table(['總量','值'],[[k,r[k]] for k in ['ordinary_head_parameters','extra_trainable_parameters','regularized_total_head_parameters','fused_total_head_parameters','additional_parameter_percent_of_word_head']])
    out+=p('正則版與融合版共用同一套普通頭、向量頭；融合把兩張分布做固定加權，所以兩版可學參數總量相同。固定詞表另列儲存量。')
    out+=table(['固定詞表','值'],[[k,r[k]] for k in ['fixed_table_scalars','fixed_table_bytes','fixed_table_MiB']])
    out+=table(['每token的dense MAC','值'],list(r['dense_macs_per_token'].items()))
    out+=p('第一種正則模型解碼走普通頭，因此表中是VH。融合模型再加QH＋DQ的投影與VD的cosine內積。前面固定詞表向量的norm可預先算好，每一步仍要算預測向量的norm及softmax。')
    return out

def make_worked(config,results):
    return [
      {'group':'E01','title':'E01：兩個輸出頭，完整更新29個參數','prompt':head_prompt(config['E01'],False),'answer':head_answer(config['E01'],results['E01'],False),'section_id':'two-gradients-meet-at-h','pages':[2,3]},
      {'group':'E02','title':'E02：融合機率後，梯度如何分到兩條路','prompt':head_prompt(config['E02'],True),'answer':head_answer(config['E02'],results['E02'],True),'section_id':'responsibility-of-each-branch','pages':[2,3]},
      {'group':'E03','title':'E03：混合兩張分布，算出最高分換人的位置','prompt':sweep_prompt(config['E03']),'answer':sweep_answer(config['E03'],results['E03']),'section_id':'mixing-logs-changes-the-answer','pages':[3]},
      {'group':'E04','title':'E04：九條句子全部算完，再追beam刪掉誰','prompt':beam_prompt(config['E04']),'answer':beam_answer(config['E04'],results['E04']),'section_id':'all-nine-paths-and-pruning','pages':[3]},
      {'group':'E05','title':'E05：逐欄讀WER，分清百分點和相對改善','prompt':wer_prompt(config['E05']),'answer':wer_answer(config['E05'],results['E05']),'section_id':'rounding-and-relative-improvement','pages':[4]},
      {'group':'E06','title':'E06：新增的參數、固定詞表與每步乘加','prompt':count_prompt(config['E06']),'answer':count_answer(config['E06'],results['E06']),'section_id':'count-the-added-head','pages':[3,4]},
    ]
