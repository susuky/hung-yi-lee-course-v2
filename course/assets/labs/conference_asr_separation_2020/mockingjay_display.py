"""Readable tables for every stored input, activation, gradient and update."""
from html import escape
import math

LABELS = {
 'raw':'原始影格','used_raw_frames':'保留的原始格數','discarded_raw':'未成組的尾格',
 'stacked':'堆疊後矩陣','stacked_shape':'堆疊後形狀','selected_stacked':'選中的堆疊位置',
 'policy_outcomes':'三種輸入分支','zero':'清零','replace':'隨機替換','keep':'保持原樣',
 'policy_probabilities':'分支機率','expected_operation_counts':'各分支操作格數的期望',
 'unselected_count':'未入選格數','expected_operation_fractions':'相對全部影格的期望比例',
 'joint_two_selected':'兩指定位置都入選的機率','both_zero_given_two_selected':'已知兩格入選，同時清零的機率',
 'both_zero_if_independent_branch':'逐格獨立抽分支時同時清零的機率',
 'both_zero_unconditional':'兩格入選且同時清零的機率',
 'same_branch_given_two_selected':'兩格入選後，操作分支相同的機率',
 'legacy':'舊程式的連續遮罩','valid_start_exclusive':'有效起點上界（不包含）','quota':'起點數',
 'chosen_starts':'抽中的起點','donor_starts':'替換來源起點','corrupted_indices':'實際被改動的位置',
 'loss_indices':'計入重建 loss 的位置','corrupted_fraction':'改動位置比例','loss_fraction':'計分位置比例',
 'original':'原始值','loss_mask':'計分遮罩',
 'bidirectional':'雙向注意力','causal_control':'只讀目前與過去的對照',
 'parameters_before':'更新前全部參數','forward_backward':'完整前向與反向','parameters_after':'更新後全部參數',
 'after_prediction':'更新後預測','after_loss':'更新後 loss',
 'masked_X':'受破壞輸入','H0':'輸入表示 H₀','Q':'query／W_Q','K':'key／W_K','V':'value／W_V',
 'raw_scores':'未套可見性遮罩的分數','allowed':'可見性矩陣','attention':'逐列注意力機率',
 'context':'上下文加權和','H':'殘差後表示 H','prediction':'預測','residual':'預測減目標',
 'absolute_error':'逐座標絕對誤差','loss':'平均 loss',
 'd_prediction':'預測梯度','d_H':'表示 H 的梯度','d_V':'value 梯度','d_attention':'注意力機率梯度',
 'd_scores':'注意力分數梯度','d_Q':'query 梯度','d_K':'key 梯度','d_H0':'輸入表示梯度',
 'd_masked_X':'受破壞輸入梯度','d_input_X_target_fixed':'固定目標時，原輸入側梯度',
 'd_target':'目標側梯度','gradients':'全部參數的數學梯度','applied_gradients':'實際用於更新的梯度',
 'raw_weights':'直接訓練混合權重','softmax_weights':'以 softmax 參數化混合權重',
 'coefficients':'混合參數','weights':'實際混合權重','mixed':'跨層混合表示','logits':'分類 logits',
 'probabilities':'正類機率','per_example_loss':'每筆 loss','d_logits':'logit 梯度',
 'd_mixed':'混合表示梯度','d_weights':'實際混合權重梯度','d_layers':'各層表示的數學梯度',
 'after':'更新後完整前向與反向',
 'pretrain':'每次聲學重建更新','pretrained_encoder':'預訓練後 encoder','pretrain_final':'預訓練終點',
 'preactivation':'tanh 前輸入','hidden':'tanh 表示','d_hidden':'tanh 表示梯度',
 'd_preactivation':'tanh 前輸入梯度','downstream':'三條下游訓練路徑',
 'frozen':'凍結預訓練 encoder','fine_tune':'微調預訓練 encoder',
 'from_initial_encoder':'從預訓練前 encoder 開始','initial_parameters':'起點參數',
 'updates':'每次更新','final_parameters':'終點全部參數','final':'終點前向與梯度',
 'accuracy':'正確率','step':'更新序號（從 0 起算）',
 'variants':'兩種模型設定','layer_parameters_components':'單層參數各項',
 'parameters_one_layer':'單層參數總數','projection_parameters':'輸入投影參數',
 'input_layernorm_parameters':'輸入 LayerNorm 參數','encoder_parameters':'encoder 參數總數',
 'MACs_per_layer':'單層矩陣乘法的 MAC','MACs_encoder_layers':'所有 encoder 層的 MAC',
 'schedule':'學習率時程','warmup_steps':'warmup 步數',
 'MAC_ratio_second_to_first':'第二模型／第一模型的 MAC 比',
 'parameter_ratio_second_to_first':'第二模型／第一模型的參數比',
 'hours':'標註小時','fractions_of_360':'相對 360h 的比例','minutes':'標註分鐘',
 'phone_comparisons':'六種方法的音素辨識比較','difference_pp':'相差百分點',
 'relative_error_reduction':'相對錯誤率降低（比例）','drop_full_to_smallest_pp':'從 360h 到 0.36h 下降的百分點',
 'LargeWS_minus_Large_pp':'各預算 WS 相對 Large 的百分點提升','mean_WS_gain_pp':'六個百分點提升的平均',
 'Base_beats_Large_hours':'Base 高於 Large 的標註時數','Base_minus_Large_pp':'Base 減 Large 的百分點',
 'low_label_comparisons':'跨預算與同預算對照','paper_table2_comparisons':'論文 Table 2 的完整對照',
 'video_table_original':'原片三任務表','model_table_original':'原論文模型設定',
}

def label(key):
    return LABELS.get(str(key), str(key).replace('_',' '))+' ['+str(key)+']'

def number(x):
    if x is None:return 'null'
    if isinstance(x,bool):return str(x).lower()
    if isinstance(x,int):return str(x)
    if isinstance(x,float):
        if not math.isfinite(x):return str(x)
        return format(x,'.12g')
    return str(x)

def table(title,headers,rows):
    h='<div class="table-scroll" tabindex="0" role="region" aria-label="'+escape(title,quote=True)+'"><table>'
    h+='<caption>'+escape(title)+'</caption><thead><tr>'
    h+=''.join('<th scope="col">'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'
    for row in rows:
        h+='<tr><th scope="row">'+escape(number(row[0]))+'</th>'
        h+=''.join('<td>'+escape(number(x))+'</td>' for x in row[1:])+'</tr>'
    return h+'</tbody></table></div>'

def scalar(x):
    return not isinstance(x,(dict,list,tuple))

def render_tree(x,title='完整數值',level=4):
    """Each leaf is rendered; vectors stay vertical and matrices keep row/column indices."""
    tag='h'+str(min(level,6))
    if isinstance(x,dict):
        out='<'+tag+'>'+escape(title)+'</'+tag+'>'
        simple=[(label(k),v) for k,v in x.items() if scalar(v)]
        if simple:out+=table(title+'：數值與設定',['項目','值'],simple)
        for k,v in x.items():
            if not scalar(v):out+=render_tree(v,title+' · '+label(k),level+1)
        return out
    if isinstance(x,(list,tuple)):
        if not x:return table(title,['項目','值'],[['內容','空陣列']])
        if all(scalar(v) for v in x):
            return table(title,['索引','值'],enumerate(x))
        if all(isinstance(v,(list,tuple)) and all(scalar(z) for z in v) for v in x):
            width=max(len(v) for v in x)
            return table(title,['列／欄']+[str(j) for j in range(width)],
                         [[i]+list(v)+['']*(width-len(v)) for i,v in enumerate(x)])
        if all(isinstance(v,dict) and all(scalar(z) for z in v.values()) for v in x):
            keys=list(dict.fromkeys(k for v in x for k in v))
            return table(title,['筆']+[label(k) for k in keys],
                         [[i]+[v.get(k,'') for k in keys] for i,v in enumerate(x)])
        return ''.join(render_tree(v,title+' · '+str(i),level) for i,v in enumerate(x))
    return table(title,['項目','值'],[[title,x]])

STYLE = """
.table-scroll{overflow:auto;max-inline-size:100%;margin-block:1rem;outline-offset:3px}
.table-scroll:focus-visible{outline:2px solid #126b72}
table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;font-size:.9rem}
th,td{padding:.35rem .6rem;text-align:right;white-space:nowrap;border-bottom:1px solid #d9e0e3}
thead{position:sticky;inset-block-start:0;z-index:2;background:#edf3f4}
tbody th{position:sticky;inset-inline-start:0;background:#f8fafb;z-index:1}
caption{text-align:left;white-space:normal;overflow-wrap:anywhere;font-weight:600;padding:.5rem 0}
h4,h5,h6{overflow-wrap:anywhere}
"""

def notebook_html(x,title):
    return '<style>'+STYLE+'</style>'+render_tree(x,title)
