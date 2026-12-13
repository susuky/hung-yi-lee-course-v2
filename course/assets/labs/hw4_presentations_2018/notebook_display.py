from html import escape
import json
import numpy as np
from IPython.display import display,HTML,Markdown

def fmt(x):
    if isinstance(x,(float,np.floating)):return f'{x:.10g}'
    if isinstance(x,(list,tuple,np.ndarray)):return '['+', '.join(fmt(y)for y in x)+']'
    if isinstance(x,dict):return json.dumps(x,ensure_ascii=False)
    return str(x)
def table(title,rows,keys=None):
    display(Markdown('### '+title))
    if not rows:return
    if keys is None:keys=list(rows[0])
    html='<div style="overflow-x:auto"><table><thead><tr>'+''.join('<th>'+escape(k)+'</th>'for k in keys)+'</tr></thead><tbody>'
    for row in rows:html+='<tr>'+''.join('<td style="padding:6px;vertical-align:top;white-space:nowrap">'+escape(fmt(row.get(k,'')))+'</td>'for k in keys)+'</tr>'
    display(HTML(html+'</tbody></table></div>'))
def values(title,obj):
    table(title,[{'量':k,'值':v}for k,v in obj.items()])
def matrix(title,arr):
    arr=np.asarray(arr);arr=arr.reshape(1,-1)if arr.ndim==1 else arr
    table(title,[{'row':i,**{str(j):v for j,v in enumerate(row)}}for i,row in enumerate(arr)])

def show(result,key):
    g=result['groups'][key]
    if key=='A1-preprocess':
        for name in ['toy_gray','binary','inverted','sampled_stride2']:matrix(name,g[name])
        table('球移到每個位置後的取樣結果',g['aliasing']);values('裁切與灰階',{k:v for k,v in g.items()if k not in ['toy_gray','binary','inverted','sampled_stride2','aliasing']})
    elif key=='A2-shapes':
        table('FC逐層參數',g['fc']);table('CNN逐層shape與參數',g['conv']);values('總計',{k:v for k,v in g.items()if k not in ['fc','conv']})
    elif key=='A3-score-comparison':
        table('原片比較表',[{'episodes':t,'NN':s[0],'CNN':s[1],'CNN-NN':delta}for t,s,delta in zip(g['original_episodes'],g['original_nn_cnn'],g['cnn_minus_nn'])]);values('自訂比賽資料',{k:g[k]for k in ['custom_score_pairs','custom_rewards','window']});table('每一個移動平均',g['rolling'])
    elif key=='A4-memory-and-batch':
        values('容量、權重與計時',{k:v for k,v in g.items()if k!='gradient_rows'});table('各局完整輸入、gradient與逐局更新',g['gradient_rows'])
    elif key=='B1-discount':
        table('逐步return',[{'t':i,'reward':r,'return':G}for i,(r,G)in enumerate(zip(g['rewards'],g['returns']))]);table('兩球連在一起',[{'t':i,'reward':r,'whole_game':g['whole_game_returns'][i],'point_reset':g['reset_at_point_returns'][i]}for i,r in enumerate(g['two_point_rewards'])]);values('設定',{'gamma':g['gamma']})
    elif key=='B2-normalized-returns':
        values('平均與母體標準差',{k:g[k]for k in ['mean','population_std','equal_return_example']});table('每一步更新權重',[{'t':i,'return':v,'centered':v-g['mean'],'normalized':g['weights'][i]}for i,v in enumerate(g['returns'])])
    elif key=='B3-policy-gradient':
        table('三筆獨立logits的一次更新',[{'state':i,**{k:g[k][i]for k in ['logits','actions','advantages','probabilities','selected_probabilities','loss_terms','gradient_logits','updated_logits','updated_probabilities']}}for i in range(len(g['actions']))]);table('兩動作期望reward：每次更新',g['bandit_trace']);values('最後的policy',{k:v for k,v in g.items()if k.startswith('bandit_')and k!='bandit_trace'})
    elif key=='B4-baseline':
        values('固定state的資料',{k:v for k,v in g.items()if k!='rows'});table('三種baseline的期望與變異',g['rows'])
    elif key=='B5-dqn-targets':
        values('DQN與Double DQN單筆計算',{k:v for k,v in g.items()if k!='tiny_q_trace'});table('每次參數更新與target複製',[{k:v for k,v in row.items()if k!='transition_rows'}for row in g['tiny_q_trace']]);table('每次更新使用的全部transition',[{'update':row['step'],**t}for row in g['tiny_q_trace']for t in row['transition_rows']])
    elif key=='C1-network-shapes':
        table('Nature逐層卷積',g['nature_conv']);values('Flatten、參數與Dueling',{k:v for k,v in g.items()if k!='nature_conv'})
    elif key=='C2-replay-memory':
        table('每種容量的實際bytes',g['memory_table']);values('型別轉換',{k:g[k]for k in ['pixels_uint8','scaled_float32','restored_uint8','minibatch_float32','wrong_direct_integer_conversion','signed_reward','unsigned_reward']});table('環狀寫入的每一步',g['ring_trace']);values('隨機抽樣',{k:g[k]for k in ['ring_capacity','random_indices','sampled_items']});table('目前仍在buffer的frame',g['remaining_frame_records']);table('每個候選四張stack',g['four_frame_stacks'])
    elif key=='C3-rmsprop':
        display(Markdown('m 欄在 centered 版本用於分母；其他版本只列為同序列的對照統計。'))
        table('四套optimizer設定',[{k:v for k,v in row.items()if k!='trace'}for row in g['variants']]);table('每步完整內部量',[{'variant':v['name'],**row}for v in g['variants']for row in v['trace']]);table('decay的舊訊號權重',g['decay_weights'])
    elif key=='C4-discount-horizon':
        table('每個距離的折扣權重',[{'steps':k,**{f"gamma={row['gamma']}":row['powers'][k]for row in g['rows']}}for k in range(len(g['rows'][0]['powers']))]);table('尺度比較',[{k:v for k,v in row.items()if k!='powers'}for row in g['rows']])
    elif key=='C5-target-epsilon':
        table('各間隔的完整複製事件',[{'interval':item['interval'],**row}for item in g['target_schedules']for row in item['rows']]);table('epsilon排程',g['epsilon_schedule']);table('互動與更新的兩個計數器',g['environment_vs_update_counter'])
    elif key=='C6-actor-critic':
        values('固定value例子的TD、GAE與value loss',{k:v for k,v in g.items()if k not in ['shared_network_one_update','by_lambda','entropy_examples']});table('lambda比較',g['by_lambda']);table('entropy例子',g['entropy_examples']);s=g['shared_network_one_update'];values('共享網路的完整設定',s['input']);table('共享網路：由value算TD、GAE與return',[{'t':i,'value':s['values'][i],'reward':s['input']['rewards'][i],'terminal':s['input']['terminals'][i],**{k:s['estimators'][k][i]for k in ['td_error','advantages','n_step_returns','lambda_returns']}}for i in range(len(s['values']))]);table('每筆forward與backward',[{'t':i,**{k:s[k][i]for k in ['preactivation','hidden','logits','probabilities','values','frozen_advantage_for_this_gradient','frozen_returns_for_this_gradient','policy_loss_terms','half_square_value_loss_terms','entropy','actor_logit_gradient','entropy_logit_gradient','combined_logit_gradient','weighted_value_gradient','hidden_gradient','preactivation_gradient']}}for i in range(len(s['values']))]);table('全部參數的gradient與更新',[{'parameter':k,'before':s['input']['parameters'][k],'gradient':s['parameter_gradients'][k],'after':s['parameters_after'][k]}for k in s['parameter_gradients']]);values('更新後的輸出',{k:s[k]for k in ['total_loss','probabilities_after','values_after']})
    elif key=='C7-workers':
        table('兩人先用相同舊θ計算',g['stale_local_gradient_updates']);table('每次先取得新的θ',g['refreshed_gradient_updates']);values('同步的一次平均更新',{k:v for k,v in g.items()if k not in ['stale_local_gradient_updates','refreshed_gradient_updates']})
    else:values(key,g)
