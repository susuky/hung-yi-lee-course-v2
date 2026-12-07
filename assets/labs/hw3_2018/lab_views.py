"""Readable full intermediate tables and figures for the twelve HW3 examples."""
from pathlib import Path
import html
import numpy as np

def f(x):
    if isinstance(x,(int,str)):return str(x)
    return f'{float(x):.10g}'
def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def mat(x,heading):
    a=np.asarray(x)
    if a.ndim==1:a=a[None,:]
    return '<h4>'+heading+'</h4>'+table(['列／欄']+list(range(a.shape[1])),[[i]+[f(v) for v in row] for i,row in enumerate(a)])
def heading(text):return '<h4>'+text+'</h4>'
def render_case(key,entry):
    p=entry['input'];r=entry['result'];out=''
    if key=='A1':
        out+=table(['量','結果'],[['輸入 shape',str(r['input_shape'])],['輸出 shape',str(r['output_shape'])],['前後元素總數',r['element_count']]])
        for i,a in enumerate(r['input']):out+=mat(a,'輸入 channel '+str(i))
        for i,a in enumerate(r['output']):out+=mat(a,'輸出 channel '+str(i))
        out+=heading('每一格的來源')+table(['輸出 c','輸出 i','輸出 j','輸入 c','輸入 h','輸入 w','值'],[[m[k] for k in ['out_channel','out_row','out_col','in_channel','in_row','in_col','value']] for m in r['mapping']])
    elif key=='A2':
        out+=heading('逐格重建誤差')+table(['位置','原圖','重建','絕對誤差'],[[i,f(a),f(b),f(e)] for i,(a,b,e) in enumerate(zip(p['original'],p['reconstructed'],r['absolute_errors']))])
        out+=table(['量','數值'],[[k,f(r[k])] for k in ['unordered_count','directed_count','cycle_sum','cycle_mean','adversarial_loss','classification_loss','weighted_classification','weighted_cycle','teaching_generator_loss']])
        out+=heading('全部無向 domain 配對')+table(['編號','domain i','domain j'],[[i,*row] for i,row in enumerate(r['unordered_pairs'],1)])
        out+=heading('全部有向轉換')+table(['編號','來源 domain','目標 domain'],[[i,*row] for i,row in enumerate(r['directed_pairs'],1)])
    elif key=='A3':
        out+=table(['來源','圖片數','均勻抽圖片的來源機率','預期張數','指定來源機率','指定後預期張數','每張圖抽樣倍率'],[[i,p['source_counts'][i],f(r['uniform_image_source_probabilities'][i]),f(r['uniform_expected_batch_counts'][i]),f(r['chosen_source_probabilities'][i]),f(r['chosen_expected_batch_counts'][i]),f(r['per_image_sampling_multiplier'][i])] for i in range(2)])
        out+=table(['量','值'],[['合計張數',r['total']],['batch size',p['batch_size']],['全部來自來源 1：均勻抽圖片',f(r['all_clear_probability_uniform'])],['全部來自來源 1：指定來源機率',f(r['all_clear_probability_chosen'])]])
    elif key=='A4':
        ks=['logits','probabilities','input_gradients','gradient_norms','point_penalties','norm_derivative_a','norm_derivative_b']
        out+=table(['x','ax+b','D(x)','∂D/∂x','g=|∂D/∂x|','(g−1)²','∂g/∂a','∂g/∂b'],[[f(p['perturbed_real'][i])]+[f(r[k][i]) for k in ks] for i in range(len(p['perturbed_real']))])
        out+=table(['量','值'],[[k,f(r[k])] for k in ['mean_penalty','weighted_penalty','penalty_gradient_a','penalty_gradient_b']])
    elif key=='B1':
        out+=table(['量','值'],[['髮色 one-hot',str(r['hair_onehot'])],['眼色 one-hot',str(r['eye_onehot'])],['23 維條件',str(r['condition'])],['條件維度',r['condition_dimension']],['生成器串接維度',r['input_dimension']],['全部顏色組合',r['full_cartesian_pairs']]])
        out+=heading('完整串接向量：前段 noise，後段 condition')+table(['座標','來源','數值'],[[i,'noise' if i<p['noise_dim'] else 'condition',f(v)] for i,v in enumerate(r['concatenated_input'])])
        out+=mat(r['hair_embedding_table'],'髮色 embedding 完整查表')+mat(r['eye_embedding_table'],'眼色 embedding 完整查表')
        out+=mat(r['concatenated_embeddings'],'取出後串接')+mat(r['projection'],'投影矩陣')+mat(r['projected_embedding'],'投影結果')
    elif key=='B2':
        out+=table(['配對','p','t','logit','未加權 BCE','未加權 logit 梯度'],[[name,f(p['probabilities'][i]),p['targets'][i],f(r['logits'][i]),f(r['unweighted_bce'][i]),f(r['unweighted_logit_gradient'][i])] for i,name in enumerate(r['pair_order'])])
        for name,v in r['variants'].items():
            out+=heading(name+'；總 loss＝'+f(v['loss']))+table(['配對','權重','加權 BCE','logit 梯度','更新後 logit','更新後 p'],[[pair]+[f(v[k][i]) for k in ['weights','weighted_terms','logit_gradients','updated_logits','updated_probabilities']] for i,pair in enumerate(r['pair_order'])])
    elif key=='B3':
        for k,label in [('content_features','內容特徵'),('style_features','風格特徵')]:out+=mat(p[k],label)
        for k,label in [
            ('content_mean','內容均值'),('style_mean','風格均值'),('centered_content','內容置中'),('centered_style','風格置中'),
            ('content_covariance','內容 covariance'),('style_covariance','風格 covariance'),
            ('content_eigenvalues','內容 eigenvalues'),('style_eigenvalues','風格 eigenvalues'),
            ('whitening_matrix','whitening 矩陣'),('coloring_matrix','coloring 矩陣'),
            ('whitened_features','whitening 後特徵'),('whitened_covariance','whitening 後 covariance'),
            ('transformed_features','coloring 並加回均值後的特徵'),('transformed_mean','結果均值'),('transformed_covariance','結果 covariance')]:out+=mat(r[k],label)
    elif key=='B4':
        out+=mat(p['stylized'],'初步風格化 Y')+mat(r['affinity'],'W：相鄰權重')+mat(r['degree'],'D 的對角線')+mat(r['laplacian'],'L＝D−W')
        for v in [r['main']]+r['sweep']:
            out+=heading('λ＝'+f(v['lambda_fit']))+mat(v['system'],'L＋λI')+mat(v['rhs'],'λY')+mat(v['solution'],'解 r')
            out+=mat(v['edge_differences'],'相鄰像素差')+mat(v['stationary_gradient'],'代回梯度 Lr＋λ(r−Y)')
            out+=table(['平滑能量','貼近 Y 的能量','總能量'],[[f(v['smooth_energy']),f(v['fit_energy']),f(v['smooth_energy']+v['fit_energy'])]])
    elif key=='C1':
        for row in r['rows']:
            out+=heading('輸入 x＝'+f(row['input']))
            for name,v in row['variants'].items():
                out+=heading(name)+table(['block','輸入','residual','相加後','輸出','局部 ∂y/∂x','局部 ∂y/∂a','局部 ∂y/∂b'],[[i+1]+[f(st[k]) for k in ['input','residual','before_output_activation','output','local_dx','local_da','local_db']] for i,st in enumerate(v['steps'])])
                out+=table(['最後輸出','∂y/∂x','∂y/∂a₁','∂y/∂a₂','∂y/∂b₁','∂y/∂b₂'],[[f(v['output']),f(v['gradient_input']),*[f(a) for a in v['gradient_a']],*[f(b) for b in v['gradient_b']]]])
    elif key=='C2':
        out+=table(['像素 p','正規化','還原','tanh(正規化值)'],[[f(pix),f(x),f(back),f(t)] for pix,x,back,t in zip(p['pixels'],r['normalized_pixels'],r['restored_pixels'],r['tanh_at_normalized'])])
        out+=mat(p['base_noise'],'固定四個方向 ε')
        for v in r['noise_rows']:
            out+=heading('σ＝'+f(v['sigma']))+mat(v['noise'],'z＝σε')+mat(v['squared_norms'],'四個向量的平方範數')
            out+=table(['d 維 Gaussian 的 E‖z‖²','參考維度 '+str(p['reference_dimension'])+' 的 E‖z‖²'],[[f(v['expected_squared_norm_d']),f(v['expected_squared_norm_reference_dimension'])]])
    elif key=='C3':
        out+=table(['分布','模式 0','模式 1'],[[k,*[f(v) for v in p[k]]] for k in ['real','current_fake','old_fake']]+[['replay_mixture',*[f(v) for v in r['replay_mixture']]]])
        for name,v in r['variants'].items():
            out+=heading(name)+table(['模式','D 的假圖分布','D*','真圖 BCE 貢獻','假圖 BCE 貢獻','當前 G loss 貢獻'],[[i]+[f(v[k][i]) for k in ['training_fake_distribution','optimal_D','real_loss_terms','fake_loss_terms','current_generator_non_saturating_terms']] for i in range(len(p['real']))])
            out+=table(['D loss（真假兩期望相加）','當前 G non-saturating loss'],[[f(v['discriminator_loss']),f(v['current_generator_loss'])]])
    elif key=='C4':
        out+=mat(p['luminance_weights'],'亮度權重')+mat(r['brightness_preserving_offset'],'保持亮度的顏色偏移 d')
        out+=table(['w·d','無條件最佳 MSE','有條件訓練後 MSE'],[[f(r['brightness_dot_offset']),f(r['unconditional_best_mse']),f(r['final_mse'])]])
        out+=table(['樣本','ℓ','s','目標 R','目標 G','目標 B','回算 gray'],[[i,f(l),f(s),*[f(x) for x in rgb],f(g)] for i,(l,s,rgb,g) in enumerate(zip(r['levels'],r['condition_signs'],r['target_rgb'],r['computed_gray']))])
        out+=mat(r['unconditional_prediction'],'只讀灰階的最佳預測')+heading('每一次普通 GD 更新前的參數、loss 與梯度')
        out+=table(['step','b_R','b_G','b_B','MSE','∂L/∂b_R','∂L/∂b_G','∂L/∂b_B'],[[v['step'],*[f(x) for x in v['parameters']],f(v['loss']),*[f(x) for x in v['gradient']]] for v in r['training_trace']])
        out+=mat(r['final_parameters'],'最後參數')+mat(r['final_prediction'],'六筆最後 RGB 預測')
    else:raise KeyError(key)
    return out

def make_plots(results,output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    paths=[]
    def save(fig,name):
        fig.tight_layout();path=output_dir/name;fig.savefig(path,bbox_inches='tight');plt.close(fig);paths.append(str(path));return str(path)
    a1=results['A1']['result'];y=np.array(a1['output'])
    fig,axes=plt.subplots(1,len(y),figsize=(6*len(y),5),squeeze=False)
    for c,ax in enumerate(axes[0]):
        ax.imshow(y[c],cmap='viridis')
        for i in range(y.shape[1]):
            for j in range(y.shape[2]):ax.text(j,i,str(y[c,i,j]),ha='center',va='center',color='white' if y[c,i,j]<np.median(y[c]) else 'black',fontsize=10)
        ax.set_title('A1 Pixel shuffle: output channel '+str(c));ax.set_xlabel('Output column');ax.set_ylabel('Output row');ax.set_xticks(range(y.shape[2]));ax.set_yticks(range(y.shape[1]))
    save(fig,'01-pixel-shuffle.png')
    fig,ax=plt.subplots(1,3,figsize=(15,4.8));a2=results['A2']['result'];a3=results['A3']['result'];a4=results['A4']['result']
    ax[0].bar(range(len(a2['absolute_errors'])),a2['absolute_errors'],color='#3d7895');ax[0].set(title='A2 Cycle reconstruction errors',xlabel='Pixel coordinate',ylabel='Absolute error');ax[0].set_xticks(range(len(a2['absolute_errors'])))
    xx=np.arange(2);ax[1].bar(xx-.18,a3['uniform_image_source_probabilities'],.36,label='Uniform over images');ax[1].bar(xx+.18,a3['chosen_source_probabilities'],.36,label='Chosen source weights');ax[1].set_xticks(xx,['Old / resized','New / clearer']);ax[1].set(title='A3 Which source enters a batch?',ylabel='Probability');ax[1].legend(fontsize=9)
    ax[2].plot(results['A4']['input']['perturbed_real'],a4['gradient_norms'],'o-',label='|dD/dx|');ax[2].axhline(1,color='gray',linestyle='--',label='Penalty target');ax[2].set(title='A4 Local gradient norm',xlabel='Perturbed real x',ylabel='Gradient norm');ax[2].legend(fontsize=9)
    save(fig,'02-domains-sources-gradient.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6));b1=results['B1']['result'];b2=results['B2']['result']
    vals=b1['concatenated_embeddings'];ax[0].bar(range(4),vals,color=['#3d7895']*2+['#d08b45']*2);ax[0].set_xticks(range(4),['hair 0','hair 1','eye 0','eye 1']);ax[0].set(title='B1 Selected embeddings',ylabel='Value');ax[0].axhline(0,color='black',linewidth=.6)
    xx=np.arange(3)
    for i,(name,v) in enumerate(b2['variants'].items()):ax[1].bar(xx+(i-1)*.25,v['logit_gradients'],.25,label=name)
    ax[1].set_xticks(xx,['real/right','real/wrong','fake/condition']);ax[1].set(title='B2 Same predictions, different gradients',ylabel='dL / d logit');ax[1].legend(fontsize=9);ax[1].axhline(0,color='black',linewidth=.6)
    save(fig,'03-condition-loss.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));b3=results['B3'];b4=results['B4']
    for label,x,marker in [('content',b3['input']['content_features'],'o'),('style',b3['input']['style_features'],'s'),('transformed',b3['result']['transformed_features'],'x')]:
        a=np.asarray(x);ax[0].scatter(a[0],a[1],s=65,label=label,marker=marker)
        prefix,offset={'content':('C',(4,9)),'style':('S',(4,-12)),'transformed':('T',(4,3))}[label]
        for i in range(a.shape[1]):ax[0].annotate(prefix+str(i),(a[0,i],a[1,i]),xytext=offset,textcoords='offset points',fontsize=8)
    ax[0].set(title='B3 Mean and covariance transfer',xlabel='Feature channel 0',ylabel='Feature channel 1');ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
    ax[1].plot(range(4),b4['input']['stylized'],'ko--',label='Initial Y')
    for v in b4['result']['sweep']:ax[1].plot(range(4),v['solution'],'o-',label='lambda='+str(v['lambda_fit']))
    ax[1].axvline(1.5,color='gray',linestyle=':',label='Weak edge');ax[1].set(title='B4 Content-guided smoothing',xlabel='Pixel position',ylabel='Value');ax[1].legend(fontsize=9);ax[1].set_xticks(range(4))
    save(fig,'04-style-smoothing.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));c1=results['C1']['result'];c2=results['C2']
    for name,marker in [('post','o'),('pre','x')]:ax[0].plot([r['input'] for r in c1['rows']],[r['variants'][name]['gradient_input'] for r in c1['rows']],marker=marker,linestyle='None',markersize=9,label=name)
    ax[0].set(title='C1 Two residual blocks: input gradient',xlabel='Input x',ylabel='d output / dx');ax[0].legend();ax[0].axhline(0,color='gray',linewidth=.6)
    ss=[r['sigma'] for r in c2['result']['noise_rows']];vv=[r['expected_squared_norm_reference_dimension'] for r in c2['result']['noise_rows']]
    ax[1].bar([str(x) for x in ss],vv,color='#3d7895');ax[1].set(title='C2 Gaussian radius: d='+str(c2['input']['reference_dimension']),xlabel='Standard deviation sigma',ylabel='Expected squared norm')
    save(fig,'05-residual-noise.png')
    fig,ax=plt.subplots(1,3,figsize=(15,4.8));c3=results['C3'];c4=results['C4']['result'];xx=np.arange(2)
    for i,(label,v) in enumerate([('real',c3['input']['real']),('current fake',c3['input']['current_fake']),('replay fake',c3['result']['replay_mixture'])]):ax[0].bar(xx+(i-1)*.24,v,.24,label=label)
    ax[0].set_xticks(xx,['mode 0','mode 1']);ax[0].set(title='C3 Replay changes the training mixture',ylabel='Probability');ax[0].legend(fontsize=8)
    ax[1].semilogy([v['step'] for v in c4['training_trace']],[v['loss'] for v in c4['training_trace']],label='Conditional colorizer');ax[1].axhline(c4['unconditional_best_mse'],linestyle='--',color='gray',label='Gray-only optimum');ax[1].set(title='C4 Actual gradient-descent training',xlabel='Update count',ylabel='Mean squared error');ax[1].legend(fontsize=8)
    img=np.stack([c4['target_rgb'],c4['unconditional_prediction'],c4['final_prediction']]);ax[2].imshow(img);ax[2].set_yticks(range(3),['Target','Gray-only','Trained']);ax[2].set_xticks(range(len(c4['target_rgb'])));ax[2].set(title='C4 Paired colors at the same gray',xlabel='Sample index')
    save(fig,'06-replay-colorizer.png')
    return paths
