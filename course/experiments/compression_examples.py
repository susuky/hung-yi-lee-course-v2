"""Reproduce the numeric examples in compression.json; Python stdlib only."""
from pathlib import Path
import json, math, heapq

OUT=Path('experiments/output/compression')
OUT.mkdir(parents=True,exist_ok=True)

def softmax(z,T=1.0):
    a=[v/T for v in z]
    m=max(a)
    e=[math.exp(v-m) for v in a]
    return [v/sum(e) for v in e]

def ce(q,p):
    return -sum(a*math.log(b) for a,b in zip(q,p) if a)

def kl(q,p):
    return sum(a*math.log(a/b) for a,b in zip(q,p) if a)

def fd(f,x,eps=1e-5):
    out=[]
    for i in range(len(x)):
        a=x[:];b=x[:];a[i]+=eps;b[i]-=eps
        out.append((f(a)-f(b))/(2*eps))
    return out

q=[.7,.2,.1]; p=[.6,.3,.1]; y=[1.,0.,0.]
z=[math.log(x) for x in p]
soft_gradient=[a-b for a,b in zip(p,q)]
hard_gradient=[a-b for a,b in zip(p,y)]
eta=.5
new_z=[a-eta*g for a,g in zip(z,soft_gradient)]
soft_target={
    'classes':['1','7','9'],'teacher':q,'student_before':p,
    'soft_ce':ce(q,p),'hard_ce':ce(y,p),
    'soft_logit_gradient':soft_gradient,'hard_logit_gradient':hard_gradient,
    'learning_rate':eta,'student_after':softmax(new_z),'soft_ce_after':ce(q,softmax(new_z))
}
assert soft_target['soft_ce_after']<soft_target['soft_ce']

teacher_logits=[3.,1.,0.];student_logits=[1.5,.5,0.]
center=lambda a:[v-sum(a)/len(a) for v in a]
limit=[(s-t)/3 for s,t in zip(center(student_logits),center(teacher_logits))]
temperatures=[]
for T in [1.,2.,10.,100.]:
    qt=softmax(teacher_logits,T);pt=softmax(student_logits,T)
    raw=[(a-b)/T for a,b in zip(pt,qt)]
    scaled=[T*(a-b) for a,b in zip(pt,qt)]
    numeric=fd(lambda zz:T*T*kl(qt,softmax(zz,T)),student_logits)
    err=max(abs(a-b) for a,b in zip(scaled,numeric))
    assert err<1e-6,(T,err)
    temperatures.append({'T':T,'teacher':qt,'student':pt,'raw_gradient':raw,
       'scaled_gradient':scaled,'scaled_kl':T*T*kl(qt,pt),
       'finite_difference_gradient':numeric,'max_abs_error':err})
T=2.;alpha=.75;qt=softmax(teacher_logits,T)
def combined_loss(zz):
    return (1-alpha)*ce(y,softmax(zz))+alpha*T*T*kl(qt,softmax(zz,T))
pt=softmax(student_logits,T);p1=softmax(student_logits)
mixgrad=[(1-alpha)*(a-b)+alpha*T*(c-d) for a,b,c,d in zip(p1,y,pt,qt)]
mixfd=fd(combined_loss,student_logits)
assert max(abs(a-b) for a,b in zip(mixgrad,mixfd))<1e-7
distillation={
 'lecture_logits':[100.,10.,1.],
 'lecture_temperatures':[{'T':T,'probabilities':softmax([100.,10.,1.],T)} for T in [1.,10.,100.]],
 'gradient_teacher_logits':teacher_logits,'gradient_student_logits':student_logits,
 'high_T_centered_logit_limit':limit,'gradient_examples':temperatures,
 'combined':{'alpha':alpha,'T':T,'loss':combined_loss(student_logits),'gradient':mixgrad,'finite_difference':mixfd},
 'ensemble_average':[sum(x)/2 for x in zip([.7,.2,.1],[.4,.5,.1])],
 'missing_digit_3':{'test_threes':1010,'errors_before_bias':133,
   'accuracy_before_bias':1-133/1010,'errors_after_test_selected_bias':14,
   'accuracy_after_test_selected_bias':1-14/1010,'bias_added':3.5}
}
values=[-.93,-.24,.36,.91];scale=.1;zero=0
integer=[min(7,max(-8,round(v/scale)+zero)) for v in values]
restored=[scale*(v-zero) for v in integer]
quant={'values':values,'bits':4,'qmin':-8,'qmax':7,'scale':scale,'zero_point':zero,
 'integer':integer,'restored':restored,'errors':[b-a for a,b in zip(values,restored)],
 'mse':sum((b-a)**2 for a,b in zip(values,restored))/len(values)}
assert integer==[-8,-2,4,7]
weights=[.5,1.3,4.3,-.1,.1,-.2,-1.2,.3,1.,3.,-.4,.1,-.5,-.1,-3.4,-5.]
# Fixed colour assignments shown in the original lecture frame at 21:25.
centers=[-.4,.4,2.9,-4.2]
groups=[1,2,2,0,1,0,0,1,1,2,0,1,0,0,3,3]
counts=[groups.count(i) for i in range(4)]
exact_centers=[sum(w for w,g in zip(weights,groups) if g==i)/counts[i] for i in range(4)]
approx=[centers[g] for g in groups]
nearest=[min(range(4),key=lambda i:abs(w-centers[i])) for w in weights]
codes=['0','10','110','111'] # Prefix-free and Huffman optimal for 6,5,3,2.
assert not any(b.startswith(a) for i,a in enumerate(codes) for j,b in enumerate(codes) if i!=j)
huffman_bits=sum(n*len(c) for n,c in zip(counts,codes))
heap=counts[:];heapq.heapify(heap);optimal=0
while len(heap)>1:
    a=heapq.heappop(heap);b=heapq.heappop(heap);optimal+=a+b;heapq.heappush(heap,a+b)
assert huffman_bits==optimal==31
codebook={'original_weights_4x4':weights,'fixed_group_indices':groups,'group_counts':counts,
 'rounded_centers':centers,'exact_group_means':exact_centers,'restored':approx,
 'squared_error':sum((a-b)**2 for a,b in zip(weights,approx)),
 'mse':sum((a-b)**2 for a,b in zip(weights,approx))/16,
 'nearest_center_next_iteration':nearest,
 'float32_original_bits':16*32,'fixed_index_bits':16*2,'codebook_bits':4*32,
 'fixed_total_bytes':(16*2+4*32)//8,'huffman_codes':codes,'huffman_index_bits':huffman_bits,
 'huffman_payload_and_codebook_packed_bytes':math.ceil((huffman_bits+4*32)/8),
 'large_skewed_example':{'N':1024,'counts':[512,256,128,128],'average_code_length':1.75,
    'dense_float32_bytes':4096,'fixed_indices_and_codebook_bytes':272,
    'huffman_payload_and_codebook_bytes':240,'huffman_code_tree_metadata':'not included'}}
assert nearest[1]==1 and groups[1]==2
w=.03;shadow=[]
for step in range(1,4):
    used=1 if w>=0 else -1
    old=w;w=max(-1,min(1,w-.1*.2))
    shadow.append({'step':step,'shadow_before':old,'binary_forward_weight':used,
      'gradient_wrt_binary_weight':.2,'learning_rate':.1,'shadow_after':w,
      'binary_after':1 if w>=0 else -1})
binary={'shadow_weight_updates':shadow,
 'lecture_table_error_percent':{'baseline':[1.30,10.64,2.44],
    'deterministic_binary_inference':[1.29,9.90,2.30],
    'stochastic_real_inference':[1.18,8.27,2.15]},
 'deterministic_error_drop_percentage_points':[a-b for a,b in zip([1.30,10.64,2.44],[1.29,9.90,2.30])]}
def conv_cost(k,I,O,H,W):
    standard=k*k*I*O;dw=k*k*I;pw=I*O
    return {'k':k,'I':I,'O':O,'Hout':H,'Wout':W,'standard_weights':standard,
      'depthwise_weights':dw,'pointwise_weights':pw,'separable_weights':dw+pw,
      'standard_MACs':H*W*standard,'separable_MACs':H*W*(dw+pw),
      'remaining_ratio':(dw+pw)/standard,'pointwise_share':pw/(dw+pw)}
patches=[list(range(1,10)),list(range(9,0,-1))]
D=[[-1,0,1,-1,0,1,-1,0,1],[0,0,0,0,1,0,0,0,0]]
P=[[1,0],[0,1],[1,1],[2,-1]]
dw=[sum(a*b for a,b in zip(x,d)) for x,d in zip(patches,D)]
two_stage=[sum(a*b for a,b in zip(row,dw)) for row in P]
dense_W=[[row[i]*D[i][j] for i in range(2) for j in range(9)] for row in P]
flat=patches[0]+patches[1]
one_stage=[sum(a*b for a,b in zip(row,flat)) for row in dense_W]
assert two_stage==one_stage==[6,5,11,7]
conv={'lecture':conv_cost(3,2,4,4,4),'larger_layer':conv_cost(3,64,128,28,28),
 'linear_two_stage':{'input_patches':patches,'depthwise_filters':D,'pointwise':P,
    'depthwise_outputs':dw,'output':two_stage,'equivalent_dense_weights':dense_W},
 'width_half':conv_cost(3,32,64,28,28),'resolution_half':conv_cost(3,64,128,14,14),
 'k1_example':conv_cost(1,64,128,28,28)}
M=N=1024
lowrank={'M':M,'N':N,'K':64,'dense_parameters':M*N,'factor_parameters':64*(M+N),
 'remaining_ratio':64*(M+N)/(M*N),'strict_saving_bound_K':M*N/(M+N),
 'K768_parameters':768*(M+N),
 'dense_float32_bytes':M*N*4,'factor_float32_bytes':64*(M+N)*4,
 'diagonal_example':{'singular_values':[4.,2.,1.,0.],'rank1_tail_squared_error':5.,
    'rank1_kept_energy':16/21,'rank1_output_for_e1':[4,0,0,0],
    'rank1_squared_output_error_e1':0,'rank1_squared_output_error_e2':4}}
conf=[.99,.98,.95,.92,.88,.84,.80,.75,.65,.55]
early_correct=[True,True,True,False,True,False,True,True,False,False]
deep_correct=[True,True,True,True,True,True,True,True,False,True]
curves=[]
for tau in [.95,.90,.80]:
    use_early=[x>=tau for x in conf]
    correct=[e if b else d for b,e,d in zip(use_early,early_correct,deep_correct)]
    macs=[2_000_000 if b else 6_000_000 for b in use_early]
    curves.append({'threshold':tau,'early_count':sum(use_early),'correct_count':sum(correct),
       'accuracy':sum(correct)/10,'mean_MACs':sum(macs)/10,'worst_case_MACs':max(macs),
       'sample_uses_early':use_early,'sample_correct':correct})
assert [(r['early_count'],r['correct_count'],r['mean_MACs']) for r in curves]==[(3,9,4800000),(4,8,4400000),(7,7,3200000)]
dynamic={'confidence':conf,'early_correct':early_correct,'deep_correct':deep_correct,
 'assumed_early_MACs':2000000,'assumed_deep_total_MACs_including_early_head':6000000,
 'deep_only_accuracy':sum(deep_correct)/10,'threshold_curve':curves,
 'best_listed_threshold_at_accuracy_at_least_point9':.95}
cost={'100_million_parameters':{'fp32_bytes':100000000*4,'int8_payload_bytes':100000000},
 'activation_1x128x56x56':{'elements':128*56*56,'fp32_bytes':128*56*56*4,'fp16_bytes':128*56*56*2},
 'assumed_latency_example':{'baseline_ms':10,'unchanged_ms':4,'changed_ms':6,'changed_part_speedup':2,
   'new_total_ms':4+6/2,'speedup':10/(4+6/2),'latency_reduction_fraction':1-(4+6/2)/10}}
data={'source_video':'xrlbLPaq_Og','computed_examples':'Teaching examples; operation counts and assumed costs, not device benchmarks.',
 'soft_target':soft_target,'distillation':distillation,'uniform_quantization':quant,
 'lecture_codebook':codebook,'binary':binary,'convolution':conv,'low_rank':lowrank,
 'dynamic':dynamic,'cost':cost}
path=OUT/'verified-examples.json'
path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'output':path.as_posix(),'verified':True,'soft_target':soft_target,
 'temperature_100':distillation['lecture_temperatures'][-1],
 'T2_gradient':temperatures[1],'high_T_limit':limit,'quantization':quant,
 'codebook':{'SSE':codebook['squared_error'],'MSE':codebook['mse'],'counts':counts,'exact_centers':exact_centers,'fixed_bytes':20,'huffman_index_bits':huffman_bits},
 'conv_large':conv['larger_layer'],'width_half':conv['width_half'],'dynamic':curves,
 'latency':cost['assumed_latency_example']},ensure_ascii=False),flush=True)
