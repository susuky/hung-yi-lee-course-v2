"""Readable, complete worked examples shared by the lesson and notebooks."""
from html import escape
import math as pymath


def f(x):
    if isinstance(x, float):
        return format(x, '.10g')
    return str(x)


def p(text):
    return '<p>' + text + '</p>'


def mb(text):
    return '<div class="math">\\[' + escape(text) + '\\]</div>'


def table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>' + ''.join('<th>' + escape(str(x)) + '</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(f(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def mat(name, values, row_names=None, col_names=None):
    if not isinstance(values[0], list):
        values = [values]
    return '<h4>' + escape(name) + '</h4>' + table(['列'] + (col_names or [str(i) for i in range(len(values[0]))]),
        [[row_names[i] if row_names else i] + row for i, row in enumerate(values)])


def prompt_w01(c):
    return p('把下列辨識稿與參考逐字對齊，求最小編輯距離、完整回溯、替換／刪除／插入數與 WER。各種編輯成本皆為 1，相同字配對成本為 0。字已轉小寫、去標點。若回溯同分，依序採對角線、刪除、插入。') + \
        table(['項目','tokens'],[['參考',' '.join(c['reference'])]] + [[f'辨識稿 {i+1}',' '.join(h)] for i,h in enumerate(c['hypotheses'])])


def answer_w01(c, r):
    out = p('先填空字串那列與那欄。每個內格比較對角線加替換成本、上方加刪除成本、左方加插入成本，留下最小值。以下矩陣的列是參考、欄是辨識稿；右下角就是最少操作數。')
    for i, row in enumerate(r['cases']):
        out += '<h4>辨識稿 ' + str(i+1) + '</h4>'
        out += mat('完整編輯距離矩陣', row['dp'], ['∅'] + row['reference'], ['∅'] + row['hypothesis'])
        out += table(['參考字','辨識字','操作'],[[a['reference'] or '∅',a['hypothesis'] or '∅',
                      {'match':'相同','substitution':'替換','deletion':'刪除','insertion':'插入'}[a['operation']]] for a in row['alignment']])
        out += table(['S','D','I','最小成本','參考長度 N','WER'],[[row['substitutions'],row['deletions'],row['insertions'],row['edit_cost'],row['reference_length'],row['wer']]])
        out += p(f"WER＝({row['substitutions']}＋{row['deletions']}＋{row['insertions']})／{row['reference_length']}＝{f(row['wer'])}，百分制為 {f(100*row['wer'])}%。")
    return out + p('分母一路固定為參考長度。重複輸出帶來的插入會增加分子，因此 WER 可以超過 1。')


def prompt_w02(c):
    out = p('對下列兩套候選計算整份語料的 BLEU-4。token 已轉小寫、去標點；四階權重各 1/4，無平滑。每句有效參考長度選最接近候選長度者，等距時選較短者。請列全部 n-gram 次數、截斷後命中、全語料 p₁…p₄、BP 與百分制 BLEU。')
    out += table(['句子','參考版本','tokens'],[[i+1,j+1,' '.join(ref)] for i,refs in enumerate(c['references']) for j,ref in enumerate(refs)])
    for system in c['systems']:
        out += table([system['name'],'候選 tokens'],[[i+1,' '.join(h)] for i,h in enumerate(system['hypotheses'])])
    return out


def answer_w02(c,r):
    out = p('每個 n-gram 的截斷值是 min（候選次數，各參考中的最大次數）。先在每一句各算命中，再加總全語料的分子與分母。')
    for system in r['systems']:
        out += '<h4>' + escape(system['name']) + '</h4>'
        for sentence in system['sentences']:
            rows=[]
            for order in sentence['orders']:
                rows += [[order['order'],' '.join(x['ngram']),x['candidate_count'],x['max_reference_count'],x['clipped_count']] for x in order['ngrams']]
            out += table([f"句 {sentence['sentence']+1}：n",'n-gram','候選次數','參考最大次數','截斷命中'],rows)
        out += table(['n','全語料命中','全語料候選總數','p_n'],[[i+1,a,b,pn] for i,(a,b,pn) in enumerate(zip(system['matches'],system['totals'],system['precisions']))])
        out += table(['句','候選長度','有效參考長度'],[[x['sentence']+1,x['hypothesis_length'],x['effective_reference_length']] for x in system['sentences']])
        out += table(['c','r','BP','四階幾何平均','BLEU（0–1）','BLEU（0–100）'],[[system['candidate_length'],system['reference_length'],system['brevity_penalty'],system['geometric_mean'],system['bleu_fraction'],system['bleu_100']]])
        out += p(f"BP＝exp(min(0,1−{system['reference_length']}/{system['candidate_length']}))＝{f(system['brevity_penalty'])}。四個 p_n 取等權幾何平均，再乘 BP，得到 {f(system['bleu_100'])} BLEU。")
    return out + p('這個過程先合計 n-gram 計數，再取比值與幾何平均；多句語料不做逐句 BLEU 的算術平均。')


def prompt_w03(c):
    out = p('以下向量採直欄記號，e＝As＋b。詞向量固定，正解索引從 0 開始。分別算 CD＝1−cos(e,E_y) 與 CS＝−ln softmax(cos(e,E_v)/τ)_y，求各個 cosine、機率、∂cos/∂e、所有參數梯度，以及各自從相同初值出發的一次普通 GD。更新 A、b，s 保持固定；另外列出傳回 s 的梯度。')
    out += mat('詞向量 E（每列一個字）',c['embeddings'],c['labels'])
    out += mat('hidden s',c['hidden']) + mat('投影 A',c['projection']) + mat('bias b',c['bias'])
    return out + table(['正解索引','正解字','τ','η'],[[c['target'],c['labels'][c['target']],c['temperature'],c['learning_rate']]])


def answer_w03(c,r):
    out = p('先做線性投影，再分別計算預測向量與每個固定詞向量的長度。cosine 的分母要包含兩邊的 norm。')
    out += mat('e＝As＋b',r['projected']) + table(['‖e‖'],[[r['projected_norm']]])
    out += table(['字','‖E_v‖','cosine','logit＝cosine/τ','CS 機率'],[[word,n,cos,z,prob] for word,n,cos,z,prob in zip(c['labels'],r['embedding_norms'],r['cosine'],r['logits'],r['probabilities'])])
    out += mb(r'J_v=\frac{E_v}{\|e\|\|E_v\|}-\frac{c_ve}{\|e\|^2}')
    out += mat('每個 cosine 對 e 的梯度 J',r['cosine_jacobian'],c['labels'])
    out += mat('CS 對各 cosine 的梯度 (p−onehot)/τ',r['cs_gradient_cosine'],col_names=c['labels'])
    out += p('CD 的 g_e＝−J_y；CS 的 g_e 是每列 J 乘上對應 cosine 梯度後加總。後面共用 g_A＝g_e sᵀ、g_b＝g_e、g_s＝Aᵀg_e。')
    for method,values in r['methods'].items():
        out += '<h4>'+method+' 的完整更新</h4>'
        out += table(['初始 loss','更新後 loss'],[[values['loss'],values['updated_loss']]])
        for key,label in [('gradient_e','g_e'),('gradient_projection','∇A'),('gradient_bias','∇b'),('gradient_hidden','∇s'),
                          ('updated_projection','A − η∇A'),('updated_bias','b − η∇b'),('updated_projected','更新後 e')]:
            out += mat(label,values[key])
        out += table(['字','更新後 cosine','更新後 CS 機率'],[[name,cos,prob] for name,cos,prob in zip(c['labels'],values['updated_cosine'],values['updated_probabilities'])])
    return out + p('兩個 loss 的尺度與目標各自不同。對照每種方法自己的更新前後，能看出它把預測方向往哪裡移；固定詞向量表在兩條更新路徑都保持原值。')


def prompt_w04(c):
    return p('固定下列 e 與詞向量，對每個 τ 計算完整 softmax 機率、正解負 log loss 與第一名。再對每個詞表大小 V，算 cosine 範圍所給的最高正解機率上界。最後把 e 乘上列出的正倍率，在第一個 τ 下重新計算。') + \
        mat('e',c['projected']) + mat('E',c['embeddings'],c['labels']) + \
        table(['項目','設定'],[['正解',c['labels'][c['target']]],['τ',str(c['temperatures'])],['V',str(c['vocabulary_sizes'])],['正倍率',str(c['positive_scales'])]])


def answer_w04(c,r):
    out = mat('固定的 cosine',r['cosine'],col_names=c['labels'])
    for row in r['temperature_rows']:
        out += '<h4>τ＝'+f(row['temperature'])+'</h4>'
        out += table(['字','logit','機率'],[[word,z,prob] for word,z,prob in zip(c['labels'],row['logits'],row['probabilities'])])
        out += table(['目標 loss','第一名字'],[[row['target_loss'],c['labels'][row['argmax']]]])
        out += table(['V','1/[1+(V−1)exp(−2/τ)]'],[[x['vocabulary'],x['upper_probability']] for x in row['ideal_cosine_bounds']])
    out += p('上界令正解 cosine＝1、其他 cosine＝−1，再把 softmax 分子分母同除 exp(1/τ)。固定實際詞表有自己的幾何關係，上界描述的是 cosine 範圍允許的極端情況。')
    for row in r['scale_rows']:
        out += table(['倍率','放大後 e'],[[row['scale'],str(row['projected'])]])
        out += table(['字','cosine','第一個 τ 下的機率'],[[word,cos,prob] for word,cos,prob in zip(c['labels'],row['cosine'],row['probabilities'])])
    return out + p('正比例放大在 cosine 的分子分母相消。τ 則直接改變 logits 的比例：排名保持，機率與 loss 改變。')


def triangle_inputs(c):
    out=''
    for key,label in [('speech_states','聲音狀態 H'),('source_states','來源狀態 S'),('query','query q'),('target_weight','目標輸出 W'),('target_bias','目標 bias b'),('embeddings','固定來源詞向量 E')]:
        out += mat(label,c[key])
    return out + table(['設定','值'],[['來源正解索引',str(c['source_targets'])],['目標詞序',str(c['target_labels'])],
                                      ['目標正解',c['target']],['τ',c['temperature']],['α',c['alpha']],['β',c['beta']],['η',c['learning_rate']]])


def prompt_w05(c):
    return p('用下面的小型三角網路算一個翻譯步驟。H、S 每列是一個狀態，q 與 context 用直欄表示；兩路分別用 a＝softmax(Mq)、c＝Mᵀa，串接 u＝[c_H;c_S]，再算 z＝Wu＋b、p＝softmax(z)。來源 S_m 直接與固定 E 做 cosine softmax。') + \
        p('總目標 L＝α/M Σ_m[−ln p_src,m(y_m)]＋β[−ln p_tgt(y)]，M 為 S 的列數。列所有 forward、來源與目標對 S 的兩條梯度、其他參數梯度，再用普通 GD 同時更新 H、S、q、W、b 一次並重算 loss。') + triangle_inputs(c)


def triangle_forward_tables(c,r):
    out=''
    for prefix,label,memory in [('speech','聲音',c['speech_states']),('source','來源',c['source_states'])]:
        out += table([label+'位置','attention logit','attention 權重'] + [f'對 context[{j}] 的貢獻' for j in range(len(memory[0]))],
                     [[i,z,a] + [a*x for x in row] for i,(row,z,a) in enumerate(zip(memory,r[prefix+'_logits'],r[prefix+'_attention']))])
        out += mat(label+' context',r[prefix+'_context'])
    out += mat('串接 context u',r['concatenated_context'])
    out += table(['目標字','logit','機率'],[[word,z,prob] for word,z,prob in zip(c['target_labels'],r['target_logits'],r['target_probabilities'])])
    for i,row in enumerate(r['source_steps']):
        out += table([f'來源步 {i} 詞索引','cosine','logit','機率','∂loss/∂cosine'],[[j,cos,z,prob,g] for j,(cos,z,prob,g) in enumerate(zip(row['cosine'],row['logits'],row['probabilities'],row['gradient_cosine']))])
        out += table(['來源正解','來源步 loss'],[[row['target'],row['loss']]])
        out += mat('來源步未乘 α/M 的狀態梯度',row['gradient_state_unweighted'])
    out += table(['來源 loss 和','來源 loss 平均','目標 loss','α×來源平均','β×目標 loss','總 loss'],[[r['source_loss_sum'],r['source_loss_mean'],r['target_loss'],r['weighted_source_loss'],r['weighted_target_loss'],r['loss']]])
    return out


def answer_w05(c,r):
    out = p('先把兩路 attention 分開正規化。下面每個 context 分量都是該路所有位置貢獻的總和。') + triangle_forward_tables(c,r['before'])
    out += p('從 target logits 開始回傳：g_z＝β(p−onehot)，∇W＝g_z uᵀ，g_u＝Wᵀg_z。把 g_u 拆回兩路，對每個 memory 位置算 attention 分數與 value 兩個貢獻。')
    out += mb(r'\begin{aligned}g_{a_i^{\rm logit}}&=a_i(M_i-c)^\top g_c,\\g_{M_i}&=a_i g_c+g_{a_i^{\rm logit}}q,\\g_q&=\sum_i g_{a_i^{\rm logit}}M_i.\end{aligned}')
    out += p('來源 CS 的 cosine 導數為 E_v/(‖S_m‖‖E_v‖)−c_v S_m/‖S_m‖²；再乘 (p_v−1[v=y])/τ 並對 v 加總。把這條來源梯度乘 α/M，與翻譯路徑對 S 的梯度相加。q 同樣收下兩個 attention 分支的梯度。')
    names={'target_logits':'目標 logits 梯度','target_weight':'∇W','target_bias':'∇b',
           'concatenated_context':'串接 context 梯度','speech_attention_logits':'聲音 attention logits 梯度',
           'source_attention_logits':'來源 attention logits 梯度','speech_states':'∇H',
           'source_states_target':'目標任務對 S 的梯度','source_states_source':'來源任務對 S 的梯度（已乘 α/M）',
           'source_states':'S 的兩條梯度合計','query_speech':'聲音分支對 q 的梯度','query_source':'來源分支對 q 的梯度','query':'q 的合計梯度'}
    for key,label in names.items():
        out += mat(label,r['before']['gradients'][key])
    out += '<h4>一次更新後的全部參數</h4>' + triangle_inputs(r['updated_parameters'])
    out += '<h4>用新參數重算</h4>' + triangle_forward_tables(r['updated_parameters'],r['after'])
    return out + p(f"總 loss：{f(r['before']['loss'])} → {f(r['after']['loss'])}。H、S 與兩路 attention 都參與這次普通 GD；固定詞向量表維持原值。")


def prompt_w06(c):
    return p('將兩套向量每列先除 L2 norm。只用 anchor 的已知對應學正交行向量映射 R，再以 XR 對齊全部 source。請列 XᵀY、奇異值、R、RᵀR、全部映射向量與 anchor 平方殘差；接著在映射前後都計算完整 cosine、每列／欄的 K 近鄰平均、CSLS 與排序。') + \
        p('P@1/P@2 只算 evaluation_indices 的保留詞。索引從 0 起。所有 K 近鄰與最終排名都先把分數四捨五入至小數點後 12 位，依此排序；同分保留原索引順序。原始分數與鄰域平均保留完整浮點值。') + \
        mat('source',c['source_vectors'],c['labels']) + mat('target',c['target_vectors'],c['labels']) + \
        table(['設定','值'],[['gold target 索引',str(c['gold_indices'])],['anchor source 索引',str(c['anchor_indices'])],['保留評估 source 索引',str(c['evaluation_indices'])],['近鄰 K',c['neighbors']]])


def retrieval_tables(c,r):
    out = mat('完整 cosine 矩陣',r['cosine'],c['labels'],c['labels'])
    out += mat('cosine 排序 key（小數點後 12 位）',[[format(x,'.12f') for x in row] for row in r['cosine_rank_keys']],c['labels'],c['labels'])
    out += table(['source','K 個 target 近鄰','r_T'],[[name,str(neighbors),mean] for name,neighbors,mean in zip(c['labels'],r['source_neighbor_indices'],r['source_neighbor_means'])])
    out += table(['target','K 個 source 近鄰','r_S'],[[name,str(neighbors),mean] for name,neighbors,mean in zip(c['labels'],r['target_neighbor_indices'],r['target_neighbor_means'])])
    out += mat('完整 CSLS＝2cos−r_T−r_S',r['csls'],c['labels'],c['labels'])
    out += mat('CSLS 排序 key（小數點後 12 位）',[[format(x,'.12f') for x in row] for row in r['csls_rank_keys']],c['labels'],c['labels'])
    out += table(['source','cosine 排名（target 索引）','CSLS 排名（target 索引）'],[[name,str(a),str(b)] for name,a,b in zip(c['labels'],r['cosine_rankings'],r['csls_rankings'])])
    out += table(['target','cosine 選作 top1 次數','CSLS 選作 top1 次數'],[[name,a,b] for name,a,b in zip(c['labels'],r['cosine_top1_counts'],r['csls_top1_counts'])])
    for metric,rows in r['metrics'].items():
        out += table([metric+'：k','保留評估索引','各詞命中（1/0）','P@k'],[[x['k'],str(x['evaluation_indices']),str(x['hits']),x['precision']] for x in rows])
    return out


def answer_w06(c,r):
    out = p('anchor 向量先正規化，再將 X_anchorᵀY_anchor 做 SVD。對行向量映射，R＝UVᵀ；用同一個 R 轉動所有 source。')
    for key,label in [('source_normalized','正規化 source X'),('target_normalized','正規化 target Y'),('cross_covariance','anchor 的 XᵀY'),('singular_values','奇異值'),('mapping','正交映射 R'),('orthogonality','RᵀR'),('mapped_source','映射後 XR')]:
        out += mat(label,r[key])
    out += table(['anchor 平方殘差'],[[r['anchor_squared_error']]])
    out += p('預設的 R 接近 90 度旋轉；約 10⁻¹⁶ 的分量是浮點計算殘差。接下來的每列與每欄近鄰都從同一張完整 cosine 矩陣挑選。')
    out += '<h4>對齊前</h4>' + retrieval_tables(c,r['before'])
    out += '<h4>對齊後</h4>' + retrieval_tables(c,r['after'])
    return out + p('最後的分母是三個保留詞，三個 anchor 只用來學映射。這組小例讓你追完每一筆近鄰與分數；原研究使用 50 個 anchor、450 個保留詞。')


PROMPTS = {'W01':prompt_w01,'W02':prompt_w02,'W03':prompt_w03,'W04':prompt_w04,'W05':prompt_w05,'W06':prompt_w06}
ANSWERS = {'W01':answer_w01,'W02':answer_w02,'W03':answer_w03,'W04':answer_w04,'W05':answer_w05,'W06':answer_w06}
TITLES = {'W01':'把 food／foot 與三個刪除逐字對齊','W02':'從所有 n-gram 重算兩套 BLEU',
          'W03':'同一個投影頭做 CD 與 CS 更新','W04':'只改溫度或向量長度，機率如何變',
          'W05':'雙 attention 與共享狀態的完整反傳','W06':'旋轉兩個空間，再逐格算 CSLS'}


def worked_html(group, config, results):
    return '<h3>' + group + '：' + TITLES[group] + '</h3><h4>題目與初值</h4>' + PROMPTS[group](config[group]) + '<h4>一步步算</h4>' + ANSWERS[group](config[group],results[group])


def notebook_style():
    return '<style>.table-scroll{overflow-x:auto;max-width:100%}table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #bbc4cc;padding:6px 9px;text-align:left;white-space:nowrap}p{line-height:1.8;max-width:76em}h3{margin-top:28px}</style>'
