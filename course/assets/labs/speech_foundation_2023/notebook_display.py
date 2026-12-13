"""完整中間表與圖；不改動 calculations.py 的數值定義。"""
import html,json,math
from pathlib import Path
from worked_specs import SPECS

PREFIX='20261123-speech-foundation-2023-full'
LABELS={
 'title':'題目','sample_rate':'取樣率（Hz）','samples':'輸入樣本數','networks':'卷積網路',
 'name':'名稱','kernels':'各層 kernel','strides':'各層 stride','duration':'秒數','layers':'每層／各層值',
 'layer':'層','input_length':'輸入長度','kernel':'kernel','stride':'該層 stride','output_length':'輸出長度',
 'effective_stride':'有效 stride（samples）','receptive_field':'感受野（samples）','nominal_hz':'名義 Hz',
 'actual_frames_per_clip_second':'本片每秒實際格數','stride_ms':'相鄰格距離（ms）','receptive_ms':'感受野（ms）',
 'first_center_sample':'第一格中心 sample','last_center_sample':'最後一格中心 sample',
 'context':'context','future_heads':'未來步預測頭','candidates':'候選向量','positive':'正例索引',
 'learning_rate':'learning rate','heads':'各未來步結果','prediction':'預測向量','scores':'分數／logits',
 'probabilities':'softmax 機率','loss':'loss','mean_loss':'平均 loss','targets':'目標向量／索引',
 'temperature':'temperature','code_logits':'碼本 logits','diversity_weight':'diversity 權重',
 'cosine':'cosine','contrastive_loss':'對比 loss','code_probabilities':'各樣本碼本機率',
 'mean_usage':'平均使用率','entropy_per_group':'各組 entropy（nats）','diversity_loss':'diversity loss',
 'minimum_diversity_loss':'均勻使用的最小值','total_loss':'總 loss','combinations':'碼字組合數',
 'first_features':'第一輪特徵','first_centers':'第一輪初始中心','second_features':'第二輪特徵',
 'second_centers':'第二輪初始中心','iterations':'迭代紀錄／次數','student_logits':'學生 logits',
 'masked_positions':'遮罩位置','first_teacher':'第一輪 teacher','second_teacher':'第二輪 teacher',
 'iteration':'迭代','centers':'本輪中心','squared_distances':'平方距離','labels':'分配標籤','counts':'數量',
 'new_centers':'更新中心','assigned_sse':'本輪分配 SSE','final_centers':'最後中心','final_distances':'最後距離',
 'final_labels':'最後標籤','final_sse':'最後 SSE','student_probabilities':'學生機率',
 'masked_loss_terms':'遮罩格 loss','mean_masked_loss':'遮罩平均 loss',
 'primary':'主要訊號','secondary':'干擾訊號','requested_db':'指定完整訊號 dB','interval':'疊音半開區間',
 'clean_labels':'乾淨標籤','primary_full_mean_energy':'主要訊號完整均方能量',
 'secondary_full_mean_energy':'干擾訊號完整均方能量','scale':'縮放係數','scaled_secondary':'縮放後干擾',
 'added_noise':'實際加入的干擾','mixed_input':'混合輸入','clean_target_labels':'乾淨 target',
 'interval_primary_energy':'區間主要能量','interval_noise_energy':'區間干擾能量','interval_db':'區間實際 dB',
 'full_scaled_source_db':'完整兩訊號縮放後 dB','frames':'frame／frame 數','projection':'固定投影',
 'codebook':'碼本／碼本索引','masked_encoder_context':'遮罩 encoder context','head_W':'head W','head_b':'head b',
 'projected':'投影後','normalized_projected':'正規化投影','normalized_codebook':'正規化碼本',
 'masked_terms':'遮罩 loss 各項','teacher_projection_gradient':'固定投影的梯度','teacher_codebook_gradient':'固定碼本的梯度',
 'layer_logits':'層權重 logits','label':'目標類別','weights':'權重','weighted_frames':'加權每格向量',
 'pooled':'時間平均向量','frozen_encoder_layers':'固定 encoder 輸出',
 'genuine':'同講者分數','impostor':'不同講者分數','accept_rule':'接受規則','thresholds':'全部門檻',
 'threshold':'threshold','false_rejects':'錯拒數','false_accepts':'錯收數','method':'求值方式','rate':'錯誤率',
 'logits':'logits','target':'完整 target','alphabet':'索引對照','paths':'全部路徑','path':'路徑',
 'collapsed':'collapse 後','probability':'機率','matched':'符合 target？','extended_labels':'擴展狀態',
 'forward':'forward 全表','target_probability':'路徑枚舉機率','forward_probability':'forward 機率',
 'posterior_state_occupancy':'逐時逐類 posterior','amounts':'各語言資料量','language_names':'語言名稱',
 'alpha':'抽樣指數 α','draws':'抽樣次數','natural_probabilities':'自然比例','power_values':'比例的 α 次方',
 'sampling_probabilities':'新抽樣機率','expected_draws':'預期抽取次數','relative_sampling_multiplier':'相對抽樣倍率',
 'total_input':'資料總量','units':'逐幀單元','vocabulary':'詞表／碼本大小','frame_rate':'每秒 frame',
 'runs':'全部 runs','unit':'單元','start_frame':'開始格','end_frame':'結束格（不含）','seconds':'秒',
 'deduplicated':'去重序列','reconstructed':'重建逐幀序列','bits_per_unit':'每 unit bits',
 'original_bits':'原序列 bits','unit_only_bits':'只存去重 unit bits','duration_bits_per_run':'每 run 長度 bits',
 'units_and_runs_bits':'unit＋run 長度 bits','original_bps':'原序列 bps','deduplicated_units_bps':'去重 unit bps',
 'unit_entropy_bits':'逐幀 unit entropy（bits）','bos_logits':'BOS logits','transition_logits':'轉移 logits',
 'temperatures':'比較溫度','uniforms':'固定 uniform 值','variants':'各溫度／版本','bos_probabilities':'BOS 機率',
 'bos_entropy_bits':'BOS entropy（bits）','steps':'完整逐步紀錄','step':'步','previous':'前一 token',
 'cdf':'累積機率 CDF','uniform':'u','chosen':'選到索引','negative_log_probability':'−ln p',
 'tokens':'tokens','sequence_probability':'整段機率','sequence_log_probability':'整段 log 機率',
 'amplitudes':'每 frame 振幅','pitch_hz':'每 frame F0（Hz）','samples_per_frame':'每 frame samples',
 'speaker_harmonics':'原諧波係數','other_speaker_harmonics':'替換諧波係數','pitch_scale':'F0 倍率',
 'time_seconds':'時間（秒）','content_amplitudes':'逐 sample 振幅','base':'原波形',
 'changed_pitch':'只改 F0','changed_speaker':'只改諧波','frequency':'逐 sample Hz','phase':'相位（rad）',
 'harmonic_components':'各諧波成分','waveform':'waveform','pitch_waveform_mse':'改 F0 的 waveform MSE',
 'speaker_waveform_mse':'改諧波的 waveform MSE','pcm_bits':'PCM 每 sample bits','channels':'聲道數',
 'content_vocabularies':'content 碼本大小','content_rate':'content Hz','pitch_vocabulary':'pitch 碼本大小',
 'pitch_rate':'pitch Hz','speaker_dimensions':'speaker 維度','speaker_component_bits':'每 speaker 維 bits',
 'duration_seconds':'片段秒數','raw_pcm_bps':'PCM bps','pitch_bits_per_frame':'每 pitch 格 bits',
 'speaker_bits_once':'每段 speaker bits','rows':'全部列','content_vocabulary':'content K',
 'content_bits_per_frame':'每 content 格 bits','content_bps':'content bps','pitch_bps':'pitch bps',
 'content_pitch_bps':'content＋pitch bps','speaker_amortized_bps':'speaker 攤提 bps',
 'total_with_speaker_bps':'含 speaker 總 bps','raw_to_content_pitch_ratio':'PCM／content+pitch 倍率','total_bits':'整段總 bits',
 'masked_spans':'遮罩半開區間','decoder_features':'每步 decoder feature','corrupted_input':'受損輸入',
 'teacher_forcing_input':'teacher-forcing 輸入','loss_terms':'各步 CE',
 'speech_features':'語音特徵','text_labels':'文字目標','unit_labels':'單元目標','text_weight':'文字 loss 權重',
 'unit_alignment':'固定單元對齊矩陣','bridge':'連續橋接矩陣','hidden_preactivation':'hidden preactivation',
 'hidden':'hidden states','text_logits':'文字 logits','text_probabilities':'文字機率','text_loss_terms':'文字 CE 各項',
 'text_loss':'文字平均 CE','bridge_states':'橋接 states','unit_context':'各單元 context',
 'unit_logits':'單元 logits','unit_probabilities':'單元機率','unit_loss_terms':'單元 CE 各項','unit_loss':'單元平均 CE',
 'gradients':'全部參數梯度','updated_parameters':'全部更新參數','features':'輸入 features','codebooks':'全部碼本',
 'stages':'各碼本完整步驟','residual_before':'量化前 residual','selected_indices':'所選索引',
 'selected_vectors':'所選向量','reconstruction':'累計重建','residual_after':'量化後 residual',
 'squared_error_per_frame':'各 frame 平方誤差','mean_squared_error':'每座標 MSE',
 'indices_time_by_codebook':'索引矩陣（時間×碼本）','final_reconstruction':'最終重建','final_residual':'最終 residual',
 'bits_per_frame':'每 frame bits','prompt_seconds':'提示秒數','semantic_rate':'semantic Hz','acoustic_rate':'acoustic Hz',
 'coarse_codebooks':'粗碼本數','total_codebooks':'總碼本數','codebook_size':'每本碼字數',
 'fine_chunk_seconds':'fine 每塊秒數','tiny_codes':'小例碼字矩陣','tiny_coarse_codebooks':'小例粗碼本數',
 'tiny_codebook_size':'小例每本碼字數','semantic_nominal_before_dedup':'整段 semantic 名義格數（去重前）',
 'prompt_semantic_nominal_before_dedup':'提示 semantic 名義格數（去重前）',
 'acoustic_frames':'整段 acoustic 格數','prompt_acoustic_frames':'提示 acoustic 格數',
 'coarse_tokens_all':'全部粗 token','fine_tokens_all':'全部細 token','new_coarse_token_positions':'新增粗 token',
 'new_fine_token_positions':'新增細 token','coarse_bps':'粗碼 bps','all_acoustic_bps':'全部聲學碼 bps',
 'tiny_coarse_order':'小例粗碼順序','tiny_fine_order':'小例細碼順序','time':'時間索引',
 'code':'碼字','offset_index':'含碼本 offset 索引','fine_chunk_boundaries':'fine 分塊邊界（秒）',
 'ar_transition':'AR 轉移 logits','ar_phone_logits':'AR 音素條件 logits','phone_features':'音素 feature',
 'embeddings':'碼字 embedding','prompt_codes':'提示碼字','nar_heads':'各 NAR head',
 'prompt_embedding':'提示平均 embedding','ar_steps':'全部 AR 時間步','previous_code':'前一碼字',
 'nar_rounds':'全部 NAR 碼本輪','previous_embedding_sum':'之前碼本 embedding 和',
 'codes_time_by_codebook':'生成碼字（時間×碼本）','joint_log_probability':'joint log probability',
 'joint_probability':'joint probability','ar_sequential_calls':'AR 依序呼叫次數',
 'nar_parallel_time_calls':'NAR 跨時間並行輪數','total_predicted_tokens':'總預測 token 數',
 'loss_gradients':'已給 waveform gradients','previous_ema_norms':'前次 EMA norm','ema_beta':'EMA β',
 'R':'目標幅度總和 R','raw_norms':'原梯度 norms','new_ema_norms':'新 EMA norms',
 'allocated_norm_targets':'各支路分配目標幅度','scales':'各支路縮放係數',
 'adjusted_gradients':'調整後 gradients','actual_adjusted_norms':'調整後實際 norms',
 'combined_gradient':'合成梯度','combined_norm':'合成梯度 norm',
 'utterances':'全部句子','reference':'正解','hypothesis':'辨識結果','edit_table':'編輯距離全表',
 'alignment':'逐字對齊','operation':'操作','errors':'錯誤總數','reference_words':'正解字數',
 'total_errors':'全部錯誤','total_reference_words':'全部正解字數','corpus_WER':'corpus WER',
 'unweighted_utterance_mean_WER':'逐句等權平均 WER','target_tokens':'目標 tokens','loss_mask':'loss mask',
 'task_examples':'任務序列範例','task':'任務','positions':'逐位置 loss','position':'位置',
 'included':'納入 loss？','weighted_loss_term':'對平均 loss 貢獻','loss_terms_included':'納入的 loss 各項',
 'window_seconds':'視窗秒數','timestamp_step_seconds':'時間 token 間距','last_timestamp_ticks':'各窗最後 ticks',
 'example_times':'量化時間例','mel_hop_samples':'Mel hop samples','encoder_stride':'encoder stride',
 'windows':'全部視窗','start':'起點','end':'終點','audio_seconds':'讀取秒數','start_sample':'起點 sample',
 'end_sample':'終點 sample','predicted_last_local_tick':'最後本地 tick',
 'predicted_last_local_seconds':'最後本地秒數','next_start':'下一起點','overlap_seconds':'重疊秒數',
 'total_covered_end':'最後到達秒數','timestamp_values':'時間 token 總值數',
 'timestamp_quantization':'時間量化表','original_seconds':'原秒數','tick':'tick',
 'reconstructed_seconds':'還原秒數','error_seconds':'誤差秒數','full_window_samples':'滿窗 samples',
 'mel_positions':'Mel 位置數','encoder_positions':'encoder 位置數','encoder_step_ms':'encoder 格距 ms',
 'hours':'各種資料小時','hour_labels':'時數類別','comparisons':'比較組',
 'base_updates':'原版 updates','base_batch':'原版 batch','v2_updates':'第二版 updates','v2_batch':'第二版 batch',
 'segment_seconds':'每片秒數','base_parameters':'基礎參數數','adapter_fraction':'adapter 比例',
 'total_hours':'資料小時總和','data_fractions':'資料比例','data_percentages':'資料百分比',
 'metric_comparisons':'全部改善比較','before':'原錯誤率','after':'新錯誤率',
 'absolute_percentage_points':'百分點差','relative_error_reduction':'相對錯誤下降率',
 'mean_relative_error_reduction':'各組相對下降平均','reduction_of_mean_error':'先平均錯誤率再求下降',
 'base_segment_exposures':'原版片段曝光次數','v2_segment_exposures':'第二版片段曝光次數',
 'exposure_ratio':'曝光量倍率','base_audio_hours_seen':'原版音訊曝光小時','v2_audio_hours_seen':'第二版音訊曝光小時',
 'adapter_parameters':'adapter 參數數','shared_encoder':'共享矩陣 Q','rq_head':'RQ head','rq_bias':'RQ bias',
 'text_head':'text head','text_bias':'text bias','text_embeddings':'文字 embeddings','text_projection':'文字投影 B',
 'durations':'各 token duration','paired_speech_features':'成對語音 features','unpaired_speech_features':'無配對語音 features',
 'speech_masked_positions':'語音遮罩位置','text_masked_positions':'文字遮罩位置','rq_labels':'RQ targets',
 'paired_labels':'成對語音 targets','rq_weight':'RQ 權重','paired_weight':'成對 ASR 權重',
 'matching_weight':'matching 權重','shared_context_mix':'固定時間混合 S',
 'duration_expansion':'duration 展開矩陣 M','expanded_text':'展開文字','projected_text':'投影文字 T',
 'masked_text':'遮罩文字','masked_speech':'遮罩語音','unpaired_speech_branch':'無配對語音分支',
 'paired_speech_branch':'成對語音分支','unpaired_text_branch':'無配對文字分支',
 'contextualized_input':'時間混合後輸入','terms':'各目標 CE','weighted_loss':'加權 loss',
 'matching_difference':'T−A','matching_loss':'matching loss','weighted_matching_loss':'加權 matching loss',
 'matching_gradient_text':'matching 對文字梯度','matching_gradient_paired_speech':'matching 對語音梯度',
 'local_radius':'local 半徑','chunk_frames':'每塊 frame','convolution_radius':'卷積半徑',
 'paper_example':'論文視野算術例','frame_step_seconds':'每格秒數',
 'local_attention_mask':'local attention mask','chunk_attention_mask':'chunk attention mask',
 'convolution_mask':'卷積 mask','local_attention_only':'只用 local attention',
 'chunk_attention_only':'只用 chunk attention','chunk_then_convolution':'chunk attention 後接卷積',
 'matrix':'可達矩陣','reachable':'可達輸入索引',
 'local_attention_scores_per_layer':'每層 local 有效配對','chunk_attention_scores_per_layer':'每層 chunk 有效配對',
 'full_attention_scores_per_layer':'每層完整 attention 配對',
 'paper_attention_only_receptive_frames':'論文 attention-only 格數',
 'paper_attention_only_receptive_seconds':'論文 attention-only 秒數',
}
def esc(x):return html.escape(str(x),quote=True)
def label(k):
 if k in LABELS:return LABELS[k]
 if k.startswith('d_'):return '梯度：'+label(k[2:])
 if k.startswith('updated_'):return '更新後：'+label(k[8:])
 return k
def scalar(x):return not isinstance(x,(list,dict))
def fmt(x):
 if x is None:return '∅'
 if x is True:return '是'
 if x is False:return '否'
 if isinstance(x,float):return format(x,'.10g')
 if isinstance(x,list):return '['+', '.join(fmt(v)for v in x)+']'
 return str(x)
def tbl(headers,rows,caption=''):
 out=('<p><strong>'+esc(caption)+'</strong></p>')if caption else ''
 out+='<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>'for h in headers)+'</tr></thead><tbody>'
 out+=''.join('<tr>'+''.join('<td>'+esc(fmt(c))+'</td>'for c in row)+'</tr>'for row in rows)
 return out+'</tbody></table></div>'
def short(x):return scalar(x)or(isinstance(x,list)and len(x)<=12 and all(scalar(v)for v in x))
def tree(x,title='',level=4):
 heading='<h'+str(min(level,6))+'>'+esc(title)+'</h'+str(min(level,6))+'>'if title else ''
 if scalar(x):return heading+tbl(['數值'],[[x]])
 if isinstance(x,dict):
  plain=[(label(k),v)for k,v in x.items()if short(v)]
  more=[(k,v)for k,v in x.items()if not short(v)]
  return heading+(tbl(['項目','數值'],plain)if plain else '')+''.join(tree(v,label(k),level+1)for k,v in more)
 if not x:return heading+'<p>空序列</p>'
 if all(scalar(v)for v in x):return heading+tbl(['索引（0 起）','值'],list(enumerate(x)))
 if all(isinstance(v,list)and all(scalar(a)for a in v)for v in x):
  cols=max(map(len,x))
  if cols>12:
   rows=[[j]+[v[j]if j<len(v)else None for v in x]for j in range(cols)]
   return heading+tbl(['原欄索引']+['原列 '+str(i)for i in range(len(x))],rows,'寬矩陣轉向顯示；所有座標保留')
  return heading+tbl(['列／欄']+list(range(cols)),[[i]+v+[None]*(cols-len(v))for i,v in enumerate(x)])
 if all(isinstance(v,dict)and all(short(a)for a in v.values())for v in x):
  keys=list(dict.fromkeys(k for v in x for k in v))
  return heading+tbl([label(k)for k in keys],[[v.get(k)for k in keys]for v in x])
 return heading+''.join(tree(v,'項 '+str(i),level+1)for i,v in enumerate(x))
def math_html(tex):return '<div class="math">\\['+html.escape(tex,quote=False)+'\\]</div>'
def exposition(key):
 s=SPECS[key]
 return '<p>'+esc(s['question'])+'</p>'+''.join(math_html(t)for t in s['formula'])+'<ol>'+''.join('<li>'+esc(t)+'</li>'for t in s['steps'])+'</ol>'
def result_html(key,result):
 # Every stored result key is included. G03 merges per-sample vectors into aligned tables.
 if key!='G03':return tree(result,'逐步結果')
 r=result
 out=tree({k:v for k,v in r.items()if k not in ['time_seconds','content_amplitudes','base','changed_pitch','changed_speaker']},'結果摘要')
 for variant in ['base','changed_pitch','changed_speaker']:
  q=r[variant];head=['sample','秒','振幅','F0 Hz','phase rad']+['諧波 '+str(i+1)for i in range(len(q['harmonic_components']))]+['waveform']
  rows=[[i,r['time_seconds'][i],r['content_amplitudes'][i],q['frequency'][i],q['phase'][i]]+[h[i]for h in q['harmonic_components']]+[q['waveform'][i]]for i in range(len(r['time_seconds']))]
  out+=tbl(head,rows,label(variant)+'：所有 sample')
 return out
def render_case(key,case,include_input=True):
 s=SPECS[key]
 out='<article class="worked-example"><h2>'+key+' · '+esc(case['title'])+'</h2>'+exposition(key)
 if include_input:out+=tree({k:v for k,v in case['input'].items()if k!='title'},'完整輸入')
 out+=result_html(key,case['result'])+'<p>'+esc(s['meaning'])+'</p></article>'
 return out
CSS="""<style>
.worked-example{max-width:1100px;line-height:1.75;font-size:15px;color:#172a35}
.worked-example h2,.worked-example h3,.worked-example h4{margin-top:1.7em}
.worked-example .table-scroll{max-width:100%;overflow-x:auto;margin:12px 0 22px}
.worked-example table{border-collapse:collapse;font-size:13px;min-width:260px}
.worked-example th,.worked-example td{padding:7px 10px;border:1px solid #cbd5dc;text-align:left;vertical-align:top;white-space:normal;overflow-wrap:anywhere}
.worked-example th{background:#e9f3f5;font-weight:650}
.worked-example tr:nth-child(even){background:#f7fafb}
.worked-example .math{overflow-x:auto;margin:16px 0}
</style>"""
