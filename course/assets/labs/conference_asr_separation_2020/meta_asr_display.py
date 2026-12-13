from html import escape


def f(x):
    if isinstance(x,bool):return '是' if x else '否'
    if isinstance(x,float):return format(x,'.10g')
    if isinstance(x,(list,tuple)):return '['+', '.join(f(z) for z in x)+']'
    return str(x)


def p(s):return '<p>'+s+'</p>'


def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(f(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def matrix(x,label='列',names=None):
    return table([label]+(names or list(range(len(x[0])))),[[i]+list(row) for i,row in enumerate(x)])


def vector_rows(names,columns):
    return table(['座標']+list(columns),[[name]+[values[i] for values in columns.values()] for i,name in enumerate(names)])


def task_inputs(c):
    h=p('共同初值 θ='+f(c['theta'])+'，inner α='+f(c['inner_lr'])+'，outer η='+f(c['outer_lr'])+'。')
    for t in c['tasks']:
        h+='<h4>'+escape(t['name'])+'</h4>'+p('support中心 a='+f(t['train_center'])+'；query中心 b='+f(t['query_center'])+'。')
        h+=p('Htr：')+matrix(t['train_hessian'])+p('Hq：')+matrix(t['query_hessian'])
    return h


def quadratic_episode(ep,full=True):
    h=p('共同 θ='+f(ep['theta'])+'；平均support loss='+f(ep['mean_train_loss'])+'；平均query loss='+f(ep['mean_query_loss'])+'。')
    for t in ep['tasks']:
        h+='<h5>'+escape(t['name'])+'</h5>'
        h+=table(['support差向量','support loss','support梯度','適應後θ′','query差向量','query loss','query梯度'],
                 [[t['train']['difference'],t['train']['loss'],t['train']['gradient'],t['adapted_theta'],t['query']['difference'],t['query']['loss'],t['query']['gradient']]])
        h+=vector_rows(range(len(ep['theta'])),{'完整MAML':t['maml_gradient'],'FOMAML':t['fomaml_gradient'],'Multi':t['multi_gradient']})
        if full:
            h+=p('inner Jacobian J：')+matrix(t['inner_jacobian'])
            h+=p('JᵀHqJ：')+matrix(t['maml_hessian'])
    h+=vector_rows(range(len(ep['theta'])),{'平均完整MAML':ep['maml_gradient'],'平均FOMAML':ep['fomaml_gradient'],'平均Multi':ep['multi_gradient']})
    return h


def neural_dataset(d):
    names=['u0','u1','b','a','c']
    h=p('當前五參數='+f(d['parameters'])+'；平均loss='+f(d['loss'])+'。')
    h+=table(['樣本','x','y','r','h','1−h²','z','p','BCE','p−y'],[[i,z['x'],z['y'],z['encoder_preactivation'],z['hidden'],z['hidden_derivative'],z['logit'],z['probability'],z['loss'],z['gradient_logit']] for i,z in enumerate(d['samples'])])
    h+=vector_rows(names,{'樣本0 ∇z':d['samples'][0]['logit_jacobian'],'樣本1 ∇z':d['samples'][1]['logit_jacobian'],
                         '樣本0 ∇L':d['samples'][0]['gradient_parameters'],'樣本1 ∇L':d['samples'][1]['gradient_parameters'],
                         '平均∇L':d['gradient']})
    for i,z in enumerate(d['samples']):
        h+=p('樣本'+str(i)+' 的 logit Hessian：')+matrix(z['logit_hessian'],names=names)
        h+=p('樣本'+str(i)+' 的 BCE Hessian：')+matrix(z['hessian_parameters'],names=names)
    h+=p('平均 BCE Hessian：')+matrix(d['hessian'],names=names)
    return h


def neural_episode(ep):
    h=p('共同 encoder='+f(ep['encoder'])+'；平均 query loss='+f(ep['mean_query_loss'])+'。')
    for t in ep['tasks']:
        h+='<h4>'+escape(t['name'])+'</h4><h5>Support 前向、梯度與 Hessian</h5>'+neural_dataset(t['support'])
        h+=vector_rows(['u0','u1','b','a','c'],{'inner前':t['initial_parameters'],'support平均梯度':t['support']['gradient'],'inner後':t['adapted_parameters']})
        h+=p('Inner Jacobian I−αH，列為更新後座標、欄為初值座標：')+matrix(t['inner_jacobian'],names=['u0','u1','b','a','c'])
        h+='<h5>Query 在更新後模型評分</h5>'+neural_dataset(t['query'])
        h+=vector_rows(['u0','u1','b','a','c'],{'回到完整五參數初值的梯度':t['maml_full_initial_gradient']})
        h+=vector_rows(['u0','u1','b'],{'經適應後encoder':t['maml_encoder_via_encoder'],'經適應後head':t['maml_encoder_via_head'],
                                      '完整encoder梯度':t['maml_encoder_gradient'],'FOMAML':t['fomaml_encoder_gradient']})
    h+=vector_rows(['u0','u1','b'],{'兩任務平均MAML':ep['maml_encoder_gradient'],'兩任務平均FO':ep['fomaml_encoder_gradient']})
    return h


def make_worked(c,r):
    out=[]
    def add(group,title,sid,prompt,answer,pages):
        out.append({'group':group,'title':title,'section_id':sid,'prompt':prompt,'answer':answer,'pages':pages})

    a,b=c['M01'],r['M01']
    prompt=p('符號索引依序為 '+f(a['symbols'])+'，每列 logits 經 softmax。Target='+f(a['target'])+'。請列舉全部路徑、逐格機率因子、路徑機率及 collapse。Collapse 先合併相鄰重複，再刪除索引0的blank。')
    prompt+=matrix(a['logits'],'時間格',a['symbols'])
    prompt+=p('把命中 target 的路徑相加得 P；算 NLL=−lnP、每條合法路徑在target條件下的機率、逐格符號 joint occupancy、conditional occupancy γ，以及全部 logit 梯度 p−γ。另算逐格 argmax 的 collapse。')
    prompt+=table(['reference','hypothesis'],[[x['reference'],x['hypothesis']] for x in a['cer_cases']])
    prompt+=p('對上面字串以代換／刪除／插入各成本1求編輯距離，列完整DP與回溯。最小成本同分依 diagonal、delete、insert順序。求每句CER、合併語料CER及逐句CER平均。')
    answer=p('先計每格softmax，所有路徑的機率各自取該格符號相乘。表中0為blank；條件機率欄對未命中target的路徑記0。')
    answer+=matrix(b['probabilities'],'時間格',a['symbols'])
    answer+=table(['路徑','各格因子','機率','collapse','命中target','條件機率'],[[z['alignment'],z['factors'],z['probability'],z['collapsed'],z['matches_target'],z['conditional_probability']] for z in b['all_alignments']])
    answer+=p('合法路徑 '+f(b['valid_alignment_count'])+' 條；P='+f(b['target_probability'])+'；NLL='+f(b['negative_log_likelihood'])+'。')
    answer+=p('先把命中target路徑對每格符號的joint mass相加：')+matrix(b['occupation_joint'],'時間格',a['symbols'])
    answer+=p('再除以P得到γ：')+matrix(b['occupation_conditional'],'時間格',a['symbols'])
    answer+=p('完整p−γ梯度：')+matrix(b['gradient_logits'],'時間格',a['symbols'])
    answer+=p('逐格argmax路徑='+f(b['greedy_alignment'])+'，collapse='+f(b['greedy_collapsed'])+'。')
    for z in b['cer_cases']:
        answer+='<h4>'+escape(z['reference'])+' → '+escape(z['hypothesis'])+'</h4>'+p('DP列為reference前綴，欄為hypothesis前綴；第0列／欄包含空字串。')+matrix(z['dp'])
        answer+=table(['操作','reference','hypothesis'],[[x['operation'],x['reference'],x['hypothesis']] for x in z['operations']])
        answer+=table(['代換','刪除','插入','總錯誤','reference字數','CER'],[[z[k] for k in ['substitute','delete','insert','errors','reference_characters','cer']]])
    answer+=p('合併錯誤='+f(b['corpus_errors'])+'，合併reference字數='+f(b['corpus_reference_characters'])+'，corpus CER='+f(b['corpus_cer'])+'；逐句CER平均='+f(b['macro_utterance_cer'])+'。')
    add('M01','CTC 全部對齊、梯度與字元編輯表','five-paths-for-ab',prompt,answer,[2,3])

    a,b=c['M02'],r['M02']
    prompt=p('兩個任務各有二次support/query loss：Ltr=½(θ−a)ᵀHtr(θ−a)、Lq=½(θ′−b)ᵀHq(θ′−b)。任務取算術平均。')+task_inputs(a)
    prompt+=p('各任務做一步θ′=θ−α∇Ltr；算J=I−αHtr、query loss與gradient、完整MAML梯度Jᵀgq、FOMAML梯度gq、Multi梯度gtr。三種方法各自做一次普通GD。全部更新後重新計support與query。最後解MAML與Multi各自的二維線性方程得到最優初值，再交叉計兩種loss。')
    answer=p('Support梯度為Htr(θ−a)。Query在適應後θ′算Hq(θ′−b)，完整MAML再乘Jᵀ。')+quadratic_episode(b['episode'])
    for name,z in b['updates'].items():
        answer+='<h4>'+name+' 一次外層更新</h4>'+vector_rows([0,1],{'使用梯度':z['gradient'],'更新後θ':z['updated_theta']})+quadratic_episode(z['after'])
    answer+='<h4>解兩個最佳化問題</h4>'+p('MAML 的A=mean(JᵀHqJ)、d=mean[JᵀHq(b−αHtr a)]；Multi的A=mean(Htr)、d=mean(Htr a)。各解Aθ=d。')
    for name in ['maml','multi']:
        answer+='<h5>'+name+'</h5>'+matrix(b[name+'_normal_matrix'])+p('右側d='+f(b[name+'_normal_rhs'])+'；解θ='+f(b[name+'_optimum'])+'。')+quadratic_episode(b['at_'+name+'_optimum'])
    add('M02','完整MAML、FOMAML與Multi的兩維梯度','a-two-dimensional-meta-gradient',prompt,answer,[2,3])

    a,b=c['M03'],r['M03']
    prompt=p('共享encoder e=(u0,u1,b)，各語言head=(a,c)。每筆x有兩格：r=xᵀu+b、h=tanh(r)、z=a h+c、p=sigmoid(z)，BCE=ln(1+exp z)−yz。每組樣本與兩個語言都取平均。')
    prompt+=p('共享初值='+f(a['encoder'])+'；inner α='+f(a['inner_lr'])+'；outer η='+f(a['outer_lr'])+'。五參數順序為(u0,u1,b,a,c)，梯度用直欄。')
    for t in a['tasks']:
        prompt+='<h4>'+t['name']+'</h4>'+p('head初值='+f(t['head'])+'。')
        prompt+=table(['split','樣本','x','y'],[[split,i,x,t[split]['y'][i]] for split in ['support','query'] for i,x in enumerate(t[split]['x'])])
    prompt+=p('每語言inner同時更新全部5參數；完整MAML用Jᵀgquery、J=I−αHsupport，outer只取前三格更新encoder。FOMAML用gquery前三格。請列每筆前向、5格梯度、5×5 Hessian，平均support梯度／Hessian、全部inner更新、query導數、完整初值梯度，以及encoder經encoder／經head兩路。兩種outer更新後，從新encoder與原輸入head重新做inner，再列完整query結果。')
    answer=p('令q=(x0,x1,1)、s=1−h²。∇z=(a s q0,a s q1,a s q2,h,1)。Logit Hessian的encoder區塊為a(−2hs)qqᵀ，encoder與a的交叉格為s q，其餘為0。BCE梯度=(p−y)∇z；Hessian=p(1−p)∇z∇zᵀ+(p−y)∇²z。')
    answer+=neural_episode(b['episode'])
    for method,z in b['outer_updates'].items():
        answer+='<h4>'+method+' outer更新與重新適應</h4>'+vector_rows(['u0','u1','b'],{'外層梯度':z['gradient_encoder'],'更新後encoder':z['updated_encoder']})
        answer+=p('Outer後兩個head初值保持='+f(z['heads_after_outer'])+'。')
        answer+='<details><summary>展開新encoder重新適應的全部前向、梯度與Hessian</summary>'+neural_episode(z['after'])+'</details>'
    add('M03','共享encoder與兩個語言頭的完整二階路徑','the-language-head-also-carries-an-encoder-gradient',prompt,answer,[2,3])

    a,b=c['M04'],r['M04']
    prompt=p('每任務Ltr=½(θ−a)ᵀHtr(θ−a)，Lq=½(θ′−b)ᵀHq(θ′−b)。下列完整輸入與前題互相獨立。')+task_inputs(a)
    prompt+=p('MAML使用mean[(I−αHtr)ᵀgq]、FOMAML使用mean[gq]、Multi使用mean[gtr]，三種方法各從共同初值獨立做'+f(a['pretrain_steps'])+'次outer更新。')
    prompt+=p('目標中心t='+f(a['target']['center'])+'，Htarget如下。目標loss=½(θ−t)ᵀHtarget(θ−t)，普通GD步長='+f(a['target']['learning_rate'])+'，每個checkpoint適應'+f(a['target']['adapt_steps'])+'步。')+matrix(a['target']['hessian'])
    prompt+=p('第0點及每次outer更新後，都複製該checkpoint重新做目標適應。請列全部來源任務inner/query、使用的outer梯度／參數更新，以及每個checkpoint的目標逐步參數／loss／梯度。最後比較三方法的目標終點loss，同分依round(loss,12)再按方法名稱。')
    answer=p('來源預訓練的步數與目標適應的步數分開計。每個checkpoint都從它自己的θ起跑，目標軌跡不串接。')
    for method,z in b['methods'].items():
        answer+='<h4>'+method+'：全部checkpoint</h4>'
        answer+=table(['checkpoint','θ','平均support loss','一步後平均query loss','目標適應後loss'],[[x['checkpoint'],x['episode']['theta'],x['episode']['mean_train_loss'],x['episode']['mean_query_loss'],x['target_adaptation']['final_loss']] for x in z['checkpoints']])
        for x in z['checkpoints']:
            answer+='<details><summary>'+method+' checkpoint '+f(x['checkpoint'])+'：來源更新與目標完整軌跡</summary>'
            answer+=quadratic_episode(x['episode'])
            answer+=vector_rows([0,1],{'使用outer梯度':x['gradient_used'],'outer後θ':x['theta_after']})
            answer+=p('此列是否繼續做outer更新：'+f(x['update_applied'])+'。最後checkpoint只評量，不再更新。')
            answer+=table(['目標步','θ','θ−t','loss','gradient'],[[y['step'],y['theta'],y['difference'],y['loss'],y['gradient']] for y in x['target_adaptation']['trajectory']])
            answer+='</details>'
        answer+=p('最終起點='+f(z['final_theta'])+'；來源support loss='+f(z['final_source_train_loss'])+'；目標適應後loss='+f(z['final_target_loss'])+'。')
    answer+=p('共'+f(b['total_outer_updates'])+'次outer更新，每方法'+f(b['target_points_per_method'])+'個目標評量點。這組設定的最低目標終點loss方法為 '+b['lowest_final_target_method']+'。')
    add('M04','每一個checkpoint都再適應一次','run-every-pretraining-update',prompt,answer,[3,4])

    a,b=c['M05'],r['M05']
    prompt=p('以下是教學用四語言／四checkpoint的完整字元錯誤數。每次留下某個目標語言，用其餘三語言dev挑checkpoint，再取所選checkpoint的該目標test結果。')
    prompt+=table(['語言','dev reference字數','test reference字數'],[[lang,a['reference_characters'][i],a['test_reference_characters'][i]] for i,lang in enumerate(a['languages'])])
    prompt+=table(['checkpoint']+a['languages'],[[a['checkpoints'][i]]+row for i,row in enumerate(a['dev_errors'])])
    prompt+=p('上表dev錯誤數；下表獨立test錯誤數：')+table(['checkpoint']+a['languages'],[[a['checkpoints'][i]]+row for i,row in enumerate(a['test_errors'])])
    prompt+=p('選擇方式='+a['selection']+'。macro是三語言CER平均，micro是錯誤總數／reference總字數。同分依round(score,12)再取較早checkpoint。請列兩種聚合分數、每目標選擇、所選test CER、四語言pooled與macro test CER。另列只看該目標自身dev會選到的點作比較。原論文適應設定FLP='+f(a['adapt_epochs']['FLP'])+'、LLP='+f(a['adapt_epochs']['LLP'])+' epochs，列入流程說明。')
    answer=p('先逐格將錯誤數除以同語言的reference字數。Dev CER：')+matrix(b['dev_cer_matrix'],names=a['languages'])
    answer+=p('Test CER：')+matrix(b['test_cer_matrix'],names=a['languages'])
    for z in b['heldout_targets']:
        answer+='<h4>留下 '+z['target']+'</h4>'+p('驗證語言='+', '.join(z['validator_languages'])+'。')
        answer+=table(['checkpoint','macro dev CER','micro dev CER'],[[step,z['validation_macro_cer'][i],z['validation_micro_cer'][i]] for i,step in enumerate(a['checkpoints'])])
        answer+=p('所選索引='+f(z['chosen_index'])+'，checkpoint='+f(z['chosen_checkpoint'])+'；取到test錯誤'+f(z['selected_test_errors'])+'／reference字數'+f(z['test_reference_characters'])+'，CER='+f(z['selected_test_cer'])+'。只看目標自身dev的比較索引='+f(z['target_own_dev_best_index_for_comparison'])+'、checkpoint='+f(z['target_own_dev_best_checkpoint_for_comparison'])+'。')
    answer+=p('四目標選定結果共'+f(b['selected_test_total_errors'])+'個錯誤／'+f(b['selected_test_total_characters'])+'字，pooled test CER='+f(b['pooled_test_cer'])+'，macro test CER='+f(b['macro_test_cer'])+'。依原論文，完成checkpoint選擇後，在指定目標FLP適應18epochs或LLP適應20epochs，再測試。')
    add('M05','四個語言輪流留下，完整算checkpoint選擇','choose-checkpoints-on-the-other-three-languages',prompt,answer,[3])

    a,b=c['M06'],r['M06']
    prompt=p('下面三份表各有4個random值與3×4對Multi／Meta，CER單位為百分比。原片來源含Te；v1含Gn。計算reference='+a['reference']+'相對Meta的百分點降低與相對降低百分比；逐格比較Meta/Multi/random；再計各目標沿三組來源的均值與population標準差（分母3）。特別讀'+a['focus_target']+'的各格。')
    for name,t in a['tables'].items():
        prompt+='<h4>'+name+'</h4>'+table(['目標','random'],list(zip(t['targets'],t['random'])))
        prompt+=table(['來源組','目標','Multi','Meta'],[[g,lang,t['multi'][i][j],t['meta'][i][j]] for i,g in enumerate(t['source_groups']) for j,lang in enumerate(t['targets'])])
    answer=p('降低百分點=reference−Meta；相對降低%=100×(reference−Meta)/reference。負的降低量表示該格Meta較高。均值／標準差描述同一份表的三種來源組合。')
    for name,z in b['tables'].items():
        answer+='<h4>'+name+'</h4>'+table(['來源組','目標','reference','Meta','降低百分點','相對降低%','Meta低於Multi','Meta低於random','Multi低於random'],[[x[k] for k in ['source_group','target','reference','meta','reduction_percentage_points','relative_reduction_percent','meta_better_than_multi','meta_better_than_random','multi_better_than_random']] for x in z['comparisons']])
        answer+=table(['目標','Multi均值','Meta均值','Multi population std','Meta population std'],[[x[k] for k in ['target','multi_mean','meta_mean','multi_population_std','meta_population_std']] for x in z['target_statistics']])
        answer+=p('12格中：Meta低於Multi '+f(z['meta_wins_multi'])+'格；Meta低於random '+f(z['meta_wins_random'])+'格；Multi低於random '+f(z['multi_wins_random'])+'格。')
        answer+=p('指定觀察的'+a['focus_target']+'：')+table(['來源組','random','Multi','Meta','降低百分點','相對降低%'],[[x[k] for k in ['source_group','random','multi','meta','reduction_percentage_points','relative_reduction_percent']] for x in z['focus_rows']])
    answer+=p('完整保留'+f(b['original_cer_count'])+'個原CER。原片Ku/TrTeLt是Meta 59.9高於Multi58.8；v1 LLP Tamil前兩組Meta較高、六語言組合改善。這些例外直接由各自原表讀出。')
    add('M06','三份原表84個值，逐格讀改善與例外','the-kurmanji-cell-and-the-always-claim',prompt,answer,[3,4])
    return out
