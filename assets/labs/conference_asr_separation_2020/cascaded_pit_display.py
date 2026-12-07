from html import escape


def f(x):
    if x is None:return '—'
    if isinstance(x,bool):return '是' if x else '否'
    if isinstance(x,float):return format(x,'.10g')
    if isinstance(x,(list,tuple)):return '['+', '.join(f(a) for a in x)+']'
    return str(x)


def p(text):return '<p>'+text+'</p>'


def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(f(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def matrix(a,label='列'):
    return table([label]+list(range(len(a[0]))),[[i]+list(row) for i,row in enumerate(a)])


def walk(a,prefix=()):
    if isinstance(a,list):
        for i,x in enumerate(a):
            yield from walk(x,prefix+(i,))
    else:yield prefix,a


def at(a,key):
    for k in key:a=a[k]
    return a


def coords(arrays):
    names=list(arrays)
    rows=[]
    for key,value in walk(arrays[names[0]]):
        rows.append(['['+','.join(str(k) for k in key)+']']+[at(arrays[n],key) for n in names])
    return table(['座標']+names,rows)


def projection(r):
    scalar=['dot','source_energy','prediction_energy','denominator','coefficient',
            'projection_energy','residual_energy','ratio','score_db']
    return (table(['量','值'],[[n,r[n]] for n in scalar])+
            coords({'投影':r['projection'],'殘差':r['residual'],
                    '分數對預測梯度':r['score_gradient_prediction']}))


def parameters(a,b=None):
    rows=[]
    for name in ['W1','b1','W2','b2']:
        for key,value in walk(a[name]):
            row=[name+'['+','.join(str(k) for k in key)+']',value]
            if b is not None:row.append(at(b[name],key))
            rows.append(row)
    return table(['參數','initial_A','initial_B'] if b is not None else ['參數','值'],rows)


def network_step(r):
    a,b=r['before'],r['after']
    html=p('更新前訓練目標='+f(a['loss'])+'；更新前動態PIT='+f(a['dynamic_pit_loss'])+
           '；本階段相鄰訓練配對切換='+f(r['training_assignment_switches'])+'。')
    html+=table(['樣本','A前活化','H=tanh(A)','Z四維輸出'],
                [[i,a['preactivation'][i],a['hidden'][i],a['flat_prediction'][i]]
                 for i in range(len(a['hidden']))])
    html+=table(['樣本','輸出','對來源0成本','對來源1成本'],
                [[i,k]+row for i,m in enumerate(a['pair_cost_matrices']) for k,row in enumerate(m)])
    html+=table(['樣本','原順序loss','交換loss','動態配對','實際訓練配對'],
                [[i]+v+[a['dynamic_labels'][i],a['training_labels'][i]]
                 for i,v in enumerate(a['candidate_losses'])])
    html+=coords({'預測Y':a['prediction'],'排好Sπ':a['aligned_sources'],
                  '殘差':a['residuals'],'平方誤差':a['coordinate_squared_errors'],
                  'gY':a['gradient_prediction']})
    html+=table(['樣本','gZ','gH','gA','gX'],
                [[i,a['gradient_flat'][i],a['gradient_hidden'][i],
                  a['gradient_preactivation'][i],a['gradient_inputs'][i]]
                 for i in range(len(a['hidden']))])
    rows=[]
    for name in ['W1','b1','W2','b2']:
        for key,value in walk(r['parameters_before'][name]):
            contributions=[at(z,key) for z in a['gradient_contributions'][name]]
            rows.append([name+'['+','.join(str(k) for k in key)+']',value]+
                        contributions+[at(a['gradients'][name],key),
                                       at(r['parameters_after'][name],key)])
    html+=table(['參數','更新前','樣本0貢獻','樣本1貢獻','樣本2貢獻','樣本3貢獻','總梯度','更新後'],rows)
    html+=p('更新後再前向：訓練目標='+f(b['loss'])+'，動態PIT='+f(b['dynamic_pit_loss'])+'。')
    html+=table(['樣本','更新後A','更新後H','更新後Z'],
                [[i,b['preactivation'][i],b['hidden'][i],b['flat_prediction'][i]]
                 for i in range(len(b['hidden']))])
    html+=table(['樣本','更新後原順序loss','更新後交換loss','動態配對','本階段訓練配對'],
                [[i]+v+[b['dynamic_labels'][i],b['training_labels'][i]]
                 for i,v in enumerate(b['candidate_losses'])])
    html+=coords({'更新後預測':b['prediction'],'排好來源':b['aligned_sources'],
                  '殘差':b['residuals'],'平方誤差':b['coordinate_squared_errors']})
    return html


def make_worked(c,r):
    out=[]
    def add(group,title,sid,prompt,answer,pages):
        out.append({'group':group,'title':title,'section_id':sid,
                    'prompt':prompt,'answer':answer,'pages':pages})

    a,b=c['P01'],r['P01']
    prompt=p('以下各例的每列是一個來源或輸出通道。成本C[k,j]是輸出k與來源j在全部F格的平均平方誤差；完整配對π的loss為N個通道成本的平均。列舉全部N!配對、每個loss及對輸出的梯度，選出PIT配對。再倒序排列輸出通道，重新列出候選成本與最小值。')
    for x in a['cases']:
        prompt+='<h4>'+x['name']+'</h4>'+p('真實來源：')+matrix(x['sources'])+p('模型輸出：')+matrix(x['predicted'])
    prompt+=p('最小值依(round(loss,12), 配對索引的字典順序)選擇，保留原始數值作計算。最後對T='+f(a['dataset_mixtures'])+'筆資料，分別計算N='+f(a['speaker_counts'])+'時的每句與整份配對數。')
    answer=p('每格導數為2(y[k,f]−s[π[k],f])/(NF)。先算成本矩陣，接著每個候選各取一列一欄，再除以N。')
    for x in b['cases']:
        answer+='<h4>'+x['name']+'：原輸出順序</h4>'+matrix(x['cost_matrix'],'輸出通道')
        answer+=table(['候選索引','π','各通道成本','平均loss'],[[i,z['permutation'],z['selected_costs'],z['loss']] for i,z in enumerate(x['all_permutations'])])
        for z in x['all_permutations']:
            answer+=p('配對 '+escape(f(z['permutation']))+' 的輸出梯度：')+matrix(z['gradient_outputs'])
        answer+=p('選中索引='+f(x['chosen_index'])+'，配對='+escape(f(x['chosen']['permutation']))+'，loss='+f(x['chosen']['loss'])+'。')
        rev=x['output_reversal']
        answer+='<h4>將全部輸出通道倒序</h4>'+matrix(rev['cost_matrix'])
        answer+=table(['π','各通道成本','平均loss'],[[z['permutation'],z['selected_costs'],z['loss']] for z in rev['all_permutations']])
        answer+=p('倒序後選 '+escape(f(rev['chosen']['permutation']))+'，loss='+f(rev['chosen']['loss'])+'。選中梯度：')+matrix(rev['chosen']['gradient_outputs'])
    answer+=table(['N','T','N!','(N!)ᵀ'],[[z['speakers'],z['mixtures'],z['per_mixture'],z['dataset_assignments']] for z in b['counts']])
    add('P01','所有配對都列出來，再算選中的梯度','calculate-both-assignments',prompt,answer,[1,2])

    a,b=c['P02'],r['P02']
    prompt=p('用下列兩來源及兩預測，直接套原文Eq.1。輸入各列已是零平均值，計算時沿原座標使用。a=s·y、E=s·s、H=y·y、D=EH−a²，分數S=10log10(a²/D)。請算四種配對的內積、能量、q=a/E、投影qs、殘差y−qs、分數與梯度，選平均分數最大的完整配對。')
    prompt+=p('來源：')+matrix(a['sources'])+p('預測：')+matrix(a['predicted'])
    prompt+=p('同分鍵為(-round(平均分數,12), π字典順序)。令混合訊號為兩來源逐格相加，算每來源基準與平均SDRi。loss取負的兩個配對分數平均，求全部輸出梯度。最後把兩個預測各乘'+escape(f(a['scales']))+'，重算選中配對的投影與分數。')
    answer=p('先用投影能量a²/E、殘差能量H−a²/E求比值；分數對預測的梯度為10/ln10×[2s/a−(2Ey−2as)/D]。')
    for k,row in enumerate(b['all_pairs']):
        for j,z in enumerate(row):
            answer+='<h4>輸出'+str(k)+' 對來源'+str(j)+'</h4>'+projection(z)
    answer+=table(['配對π','逐通道分數dB','平均分數dB'],[[z['permutation'],z['scores_db'],z['mean_score_db']] for z in b['permutations']])
    answer+=p('選中π='+escape(f(b['chosen_permutation']))+'；負平均分數loss='+f(b['loss_negative_mean_score'])+'。對每個選中分數的梯度乘−1/2：')+matrix(b['loss_gradient_outputs'],'輸出通道')
    answer+=p('混合訊號x='+escape(f(b['mixture']))+'。')
    for j,z in enumerate(b['mixture_baseline_by_source']):
        answer+='<h4>混合訊號對來源'+str(j)+'的基準</h4>'+projection(z)
    answer+=table(['通道','對應來源','SDRi'],[[k,j,b['improvements_db'][k]] for k,j in enumerate(b['chosen_permutation'])])
    answer+=p('平均SDRi='+f(b['mean_improvement_db'])+' dB。')
    for scale,rows in zip(b['scales'],b['scaled_selected_pairs']):
        for k,z in enumerate(rows):
            answer+='<h4>倍率'+f(scale)+'，通道'+str(k)+'</h4>'+projection(z)
    answer+=p('縮放後的分子分母同乘倍率平方，分數相消；投影與殘差則跟著改變。梯度對應到新的預測座標，也會依倍率反向縮放。')
    add('P02','投影、SDRi與波形梯度，一次算完整','project-a-four-coordinate-waveform',prompt,answer,[2,4])

    a,b=c['P03'],r['P03']
    prompt=p('先做固定能量配對：mask=1的格保留，平均能量=有效格振幅平方和/有效格數，較大者給通道0，同分按來源索引。再對三對embedding做受限二群聚類：每對必須各進一群，距離為平方歐氏距離。')
    prompt+=table(['句','來源','訊號','active mask'],[[i,j,v,a['active_masks'][i][j]] for i,pair in enumerate(a['signals']) for j,v in enumerate(pair)])
    prompt+=table(['句','來源0 embedding','來源1 embedding'],[[i]+x for i,x in enumerate(a['embedding_pairs'])])
    prompt+=p('初始兩群中心：')+matrix(a['initial_centroids'],'群')
    prompt+=p('原順序成本A=d00+d11，交換成本B=d01+d10；若round(A,12)&lt;round(B,12)採原順序，否則交換。全部句子指派完成後，各群成員取平均更新中心；配對與上輪相同時記錄後結束，最多'+f(a['max_iterations'])+'輪。請列全部距離、成本、成員、新中心及SSE。')
    answer='<h4>能量配對</h4>'+table(['句','來源','各格平方','有效能量和','有效格數','平均有效能量'],[[i,j,z['squared'],z['active_energy_sum'],z['active_frames'],z['mean_active_energy']] for i,row in enumerate(b['energy_assignment']) for j,z in enumerate(row['sources'])])
    answer+=table(['句','輸出0／1接來源'],[[z['mixture'],z['source_indices_for_output_channels']] for z in b['energy_assignment']])
    for tr in b['clustering_trace']:
        answer+='<h4>聚類第'+str(tr['iteration'])+'輪</h4>'+p('更新前中心：')+matrix(tr['centroids_before'])
        for z in tr['pairs']:
            answer+=p('句'+str(z['mixture'])+'，列為來源、欄為群的距離矩陣：')+matrix(z['distances_source_by_cluster'])
        answer+=table(['句','A原順序','B交換','比較鍵','群0／1接來源','無限制最近群','選中成本'],[[z['mixture'],z['identity_cost'],z['swapped_cost'],z['cost_keys'],z['source_indices_for_clusters'],z['unconstrained_nearest_clusters'],z['selected_cost']] for z in tr['pairs']])
        answer+=table(['群','成員0','成員1','成員2','新中心'],[[k]+row+[tr['centroids_after'][k]] for k,row in enumerate(tr['members_by_cluster'])])
        answer+=table(['更新中心前SSE','更新中心後SSE','配對與上輪相同'],[[tr['sse_before_centroid_update'],tr['sse_after_centroid_update'],tr['assignment_unchanged']]])
    answer+=p('最後各句的群0／1來源索引：'+escape(f(b['final_assignments']))+'。聚類收斂：'+f(b['converged'])+'。')+matrix(b['final_centroids'],'最終群中心')
    add('P03','平均能量與受限聚類，逐輪完成指派','a-constrained-clustering-round',prompt,answer,[2])

    a,b=c['P04'],r['P04']
    prompt=p('下面每列是一輪，每欄是一筆混合句，0代表原順序、1代表交換。請算每輪對上一輪的切換數/比例，以及對固定參考epoch '+f(b['reference_epoch'])+'的差異數/比例，再列全部輪數兩兩之間的Hamming差異。第一輪沒有前一輪，該值記「—」。')
    prompt+=matrix(a['labels_by_epoch'],'第1列起依序epoch1–6')
    prompt+=p('另有模型輸出[t,−t]、來源[1,−1]，兩種平均MSE分別為(t−1)²與(t+1)²。對t='+escape(f(a['boundary_coordinates']))+'列兩種loss/導數與選中分支。成本相等時選原順序；說明t=0的左右導數。')
    answer=table(['epoch','labels','相鄰改變句索引','切換數','切換比例','相對參考不同句','差異數','差異比例'],[[z['epoch'],z['labels'],z['changed_mixture_indices'],z['adjacent_switches'],z['adjacent_switch_rate'],z['reference_difference_indices'],z['reference_differences'],z['reference_difference_rate']] for z in b['epochs']])
    answer+=p('全部epoch兩兩Hamming差異：')+matrix(b['pairwise_hamming_counts'],'epoch索引')
    answer+=table(['t','LI','LS','LI導數','LS導數','選中0/1','選中loss','選中分支梯度'],[[z[k] for k in ['t','identity_loss','swapped_loss','identity_gradient','swapped_gradient','chosen_index','chosen_loss','chosen_gradient']] for z in b['boundary']])
    answer+=p('負t選交換分支，正t選原順序。t=0的最小值函數左導數+2、右導數−2，因此普通導數不存在；表中−2是明訂同分規則選中的分支梯度。')
    add('P04','相鄰切換、固定參考與配對折點','compare-adjacent-and-reference-counts',prompt,answer,[2,3,4])

    a,b=c['P05'],r['P05']
    prompt=p('四筆資料各有兩來源、各兩個座標。輸入X為同句兩來源逐格相加。橫列模型A=XW1+b1、H=tanh(A)、Z=HW2+b2，再把每列四維Z按通道0兩格、通道1兩格排回Y。W1:2×2、b1:2、W2:2×4、b2:4，共18參數。')
    prompt+=table(['樣本','來源0','來源1','混合輸入'],[[i]+s+[b['mixture_inputs'][i]] for i,s in enumerate(a['sources'])])
    prompt+=parameters(a['initial_A'],a['initial_B'])
    prompt+=p('每筆先比較兩配對的平均MSE，以(round(loss,12), π字典順序)選取。全批次loss為四筆所有16格平方誤差的平均；選中配對在該次求梯度中固定。普通GD步長η='+f(a['learning_rate'])+'。第一段由initial_A做PIT '+f(a['phase_steps'][0])+'步，在第'+f(a['label_snapshot_step'])+'次更新後重新走完整批次並保存配對。第二段重設initial_B，固定該配對訓練'+f(a['phase_steps'][1])+'步。第三段接續第二段終點恢復PIT '+f(a['phase_steps'][2])+'步。')
    prompt+=p('另由同一initial_A連續做PIT '+f(sum(a['phase_steps']))+'步作等更新數比較。請列每步前向值、全部配對成本、16格誤差、反向值、四樣本對18個共享參數的貢獻、總梯度、更新後18參數與更新後loss。')
    answer=p('gY=2(Y−Sπ)/16，排成gZ後，gW2=HᵀgZ、gb2逐樣本加總；gH=gZ W2ᵀ；gA=gH⊙(1−H²)；gW1=XᵀgA、gb1逐樣本加總，gX=gA W1ᵀ。下面每個詳細步驟的共享參數表，把四筆貢獻與總梯度放在同一列。')
    answer+=table(['保存時點','固定配對'],[[b['label_snapshot_after_update'],b['fixed_assignments']]])
    for phase_key,label in [('stage1','第一階段PIT'),('stage2','第二階段：重設後固定配對'),('stage3','第三階段：接續後恢復PIT'),('continuous_pit','等步數連續PIT')]:
        z=b[phase_key]
        answer+='<h4>'+label+'</h4>'+p('這個階段的完整起始參數：')+parameters(z['initial_parameters'])
        answer+=table(['步','更新前訓練loss','更新後訓練loss','更新後動態PIT','相鄰訓練配對切換'],[[v['step'],v['before']['loss'],v['after']['loss'],v['after']['dynamic_pit_loss'],v['training_assignment_switches']] for v in z['trace']])
        for tr in z['trace']:
            answer+='<details><summary>'+label+'第'+str(tr['step'])+'步：全部前向、梯度與更新</summary>'+network_step(tr)+'</details>'
        answer+=p('本階段最終參數：')+parameters(z['final_parameters'])
    answer+=p('第三階段的起始參數逐格等於第二階段終點：'+f(b['stage3_start_equals_stage2_end'])+'。')
    answer+=table(['時點','更新數','動態PIT MSE'],[[z['name'],z['updates'],z['dynamic_pit_loss']] for z in b['summary']])
    answer+=p('這組資料的等步數連續PIT得到較低MSE。把第二階段重設與每一段可用更新次數保留在完整紀錄中，就能追到這次結果；改參數版會重新計算所有步驟。')
    add('P05','18參數三階段訓練與等步數基準','backpropagate-the-selected-matching',prompt,answer,[2,3,4])

    a,b=c['P06'],r['P06']
    prompt=p('以下完整保留原論文Table 1與Table 2。請以Table 1第'+f(a['reference_row'])+'列（0起算，'+escape(b['reference_method'])+'）為參考，逐列算valid/test差值；再用Table 2最後一列減其他列的兩個分數。最後算固定L=80、完整三段相對PIT的增益，以及第三段相對第二段的增益。')
    prompt+=table(['列','方法','valid SDRi','test SDRi','相對最終配對不同%'],[[i,z['method'],z['valid_db'],z['test_db'],z['different_percent']] for i,z in enumerate(a['table1'])])
    prompt+=table(['方法','參數百萬數','SI-SNRi','SDRi','本文重做*'],[[z['method'],z['parameters_million'],z['si_snri_db'],z['sdri_db'],z['author_reimplementation']] for z in a['table2']])
    prompt+=p('Fig.2柱值如下，右軸2000筆=10%；由此推得T=20000，換算每柱比例。灰柱比較L=80配對，Table 1最後一欄比較第三段epoch300。')
    prompt+=table(['L','與L80不同筆數'],list(zip(a['fig2_L'],a['fig2_counts'])))
    prompt+=p('原圖明標分數：')+table(['L','valid','test'],[[z['L'],z['valid_db'],z['test_db']] for z in a['fig2_labeled_scores']])
    answer=table(['方法','valid','test','已報差異%','valid對參考差','test對參考差'],[[z['method'],z['valid_db'],z['test_db'],z['reported_difference_percent'],z['valid_delta_db'],z['test_delta_db']] for z in b['table1_deltas']])
    answer+=table(['方法','參數百萬數','SI-SNRi','SDRi','最後列減本列SI-SNRi','最後列減本列SDRi'],[[z['method'],z['parameters_million'],z['si_snri_db'],z['sdri_db'],z['final_minus_sisnri_db'],z['final_minus_sdri_db']] for z in b['table2_final_comparison']])
    answer+=table(['L','差異數','推得分母下的百分比'],[[z['L'],z['different_labels'],z['percent_inferred_from_axis']] for z in b['fig2_counts_and_rates']])
    answer+=table(['比較','dB'],[['第二段test對PIT',b['stage2_test_gain_over_pit']],['第三段test對PIT',b['stage3_test_gain_over_pit']],['第三段對第二段test',b['stage3_incremental_test_gain']],['第三段valid對PIT',b['stage3_valid_gain_over_pit']]])
    answer+=p('Table 1的17.74在Table 2以一位小數列為17.7。Fig.2的17.56/17.23標在L=40；這一題只把原圖明標的分數轉成數字，其他曲線點可在原圖繼續閱讀。')
    add('P06','原圖兩種差異與全部結果表的增益','compute-the-gains-with-the-right-column',prompt,answer,[3,4])
    return out
