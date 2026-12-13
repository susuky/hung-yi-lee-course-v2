"""Delta Chinese QA: small, reproducible calculations.
Run from the project root: python experiments/finalqa2017_examples.py
"""
from pathlib import Path
from collections import Counter
import csv,io,json,math,re
import numpy as np

OUT=Path(__file__).resolve().parent/'output'/'finalqa2017'
def softmax(x,axis=-1):
    x=np.asarray(x,dtype=float); z=x-np.max(x,axis=axis,keepdims=True)
    y=np.exp(z);return y/y.sum(axis=axis,keepdims=True)
def bag_f1(pred,gold):
    common=sum((Counter(pred)&Counter(gold)).values())
    if common==0:return 0.
    return 2*common/(len(pred)+len(gold))
def all_occurrences(text,answer):
    return [i for i in range(len(text)-len(answer)+1) if text[i:i+len(answer)]==answer]
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x
def offset_example():
    context='《2017》\nGAI和PG ONE是冠軍。GAI再次出現。'
    answer='GAI和PG ONE';start=context.index(answer);end=start+len(answer)-1
    tokens=['《','2017','》','\n','GAI','和','PG',' ','ONE','是','冠軍','。','GAI','再次','出現','。']
    assert ''.join(tokens)==context
    mapped=[];pos=0
    for token in tokens:
        mapped.append({'token':token,'start':pos,'end_exclusive':pos+len(token)})
        pos+=len(token)
    second=all_occurrences(context,'GAI')[1]
    output=io.StringIO(); writer=csv.writer(output,lineterminator='\n')
    writer.writerow(['id','answer_text']);writer.writerow(['toy-question',' '.join(map(str,range(start,end+1)))])
    return {'context':context,'characters':[{'index':i,'character':c} for i,c in enumerate(context)],
            'answer':answer,'start_inclusive':start,'end_inclusive':end,'end_exclusive':end+1,
            'submission_positions':list(range(start,end+1)),'csv':output.getvalue(),'word_offsets':mapped,
            'repeated_answer':{'text':'GAI','all_starts':all_occurrences(context,'GAI'),'annotated_start':second,
             'first_find':context.find('GAI'),'correct_slice':context[second:second+3]},
            'inside_word_boundary':{'context':'廣州市','token':['廣州市'],'gold':'廣州','gold_range':[0,2],
             'whole_token_range':[0,3],'whole_token_f1':bag_f1(list('廣州市'),list('廣州'))}}
def unicode_example():
    text='甲𠮷A\n乙'
    units=[];u8=0;u16=0
    for i,c in enumerate(text):
        units.append({'character':c,'python_codepoint_index':i,'utf8_byte_start':u8,'utf16_unit_start':u16})
        u8+=len(c.encode('utf-8'));u16+=len(c.encode('utf-16-le'))//2
    return {'text':text,'mapping':units,'python_length':len(text),'utf8_length':u8,'utf16_length':u16,
            'note':'The original course examples are zero-based characters. Python indexes Unicode code points; JavaScript string indexes UTF-16 code units. Keep one explicit indexing convention.'}
def masked_example():
    logits=np.array([1.,2.,1000.]);mask=np.array([True,True,False])
    p=softmax(np.where(mask,logits,-np.inf));grad=p.copy();grad[0]-=1
    return {'logits':logits,'valid_mask':mask,'probabilities':p,'target':0,
            'loss':-math.log(p[0]),'logit_gradient':grad,'unmasked':softmax(logits)}
def attention_example():
    h=np.array([[1.,0.],[0.,1.],[1.,1.]])
    q=np.array([1.,2.]);score=h@q;a=softmax(score);c=a@h;u=np.array([.4,-.7])
    ds=a*((h-c)@u);dq=h.T@ds;dh=a[:,None]*u+ds[:,None]*q
    return {'keys_and_values':h,'query':q,'scores':score,'attention':a,'context':c,
            'upstream_context_gradient':u,'score_gradient':ds,'query_gradient':dq,'shared_key_value_gradient':dh}
def aoa_example():
    m=np.array([[2.,0.],[1.,1.],[0.,3.]])
    alpha=softmax(m,axis=0);beta_rows=softmax(m,axis=1);beta=beta_rows.mean(axis=0)
    final=alpha@beta
    return {'interaction_scores_document_by_query':m,'document_attention_per_query':alpha,
            'query_attention_per_document':beta_rows,'mean_query_attention':beta,
            'attended_document_attention':final,'sum':final.sum(),
            'document_tokens':['英國','法國','英國'],'word_probability':{'英國':final[0]+final[2],'法國':final[1]}}

def shared_pointer_example():
    E=np.array([[0.,0.],[.2,-.1],[.7,.4],[-.3,.8],[.5,-.6]])
    Ws=np.array([[.6,-.2],[.1,.5]]);We=np.array([[-.4,.3],[.7,.2]])
    qi=np.array([1,2]);pi=np.array([2,3,1,4]);targets=[1,2]
    def forward(e,ws,we,derivatives=False):
        q=e[qi].mean(axis=0);h=e[pi];scores=np.stack([h@ws@q,h@we@q]);ps=softmax(scores,axis=1)
        loss=float(sum(np.logaddexp.reduce(s)-s[t] for s,t in zip(scores,targets)))
        if not derivatives:return loss
        gs=ps.copy();gs[np.arange(2),targets]-=1
        gcontext=gs[0,:,None]*(ws@q)+gs[1,:,None]*(we@q)
        gq=ws.T@(h.T@gs[0])+we.T@(h.T@gs[1])
        eg_context=np.zeros_like(e);np.add.at(eg_context,pi,gcontext)
        eg_question=np.zeros_like(e);np.add.at(eg_question,qi,np.tile(gq/len(qi),(len(qi),1)))
        return {'loss':loss,'question_vector':q,'context_vectors':h,'scores':scores,'probabilities':ps,
            'score_gradients':gs,'question_vector_gradient':gq,'context_vector_gradient':gcontext,
            'embedding_gradient_from_passage':eg_context,'embedding_gradient_from_question':eg_question,
            'embedding_gradient':eg_context+eg_question,
            'Ws_gradient':np.outer(h.T@gs[0],q),'We_gradient':np.outer(h.T@gs[1],q)}
    before=forward(E,Ws,We,True);grads=[before['embedding_gradient'],before['Ws_gradient'],before['We_gradient']]
    fd=[];eps=1e-6
    for a in [E,Ws,We]:
        v=np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            old=a[idx];a[idx]=old+eps;plus=forward(E,Ws,We);a[idx]=old-eps;minus=forward(E,Ws,We)
            a[idx]=old;v[idx]=(plus-minus)/(2*eps)
        fd.append(v)
    eta=.2;new=[a-eta*g for a,g in zip([E,Ws,We],grads)]
    return {'embedding':E,'Ws':Ws,'We':We,'question_ids':qi,'passage_ids':pi,'targets_start_end':targets,
            'before':before,'finite_differences':fd,'max_gradient_error':max(float(np.max(abs(a-b))) for a,b in zip(grads,fd)),
            'learning_rate':eta,'after_embedding':new[0],'after_Ws':new[1],'after_We':new[2],
            'after':forward(*new,True),'parameter_count':sum(x.size for x in [E,Ws,We])}
def span_decoding_example():
    def enumerate_spans(ps,pe,max_len):
        return [{'start':s,'end':e,'probability':float(ps[s]*pe[e])}
                for s in range(len(ps)) for e in range(s,min(len(ps),s+max_len))]
    a=np.array([.35,.4,.25]);b=np.array([.5,.1,.4]);all1=enumerate_spans(a,b,3)
    c=np.array([.45,.4,.15]);d=np.array([.05,.3,.65]);all2=enumerate_spans(c,d,3);short=enumerate_spans(c,d,2)
    z=sum(x['probability'] for x in all2)
    return {'invalid_independent_argmax':{'start_probs':a,'end_probs':b,'argmax':[int(a.argmax()),int(b.argmax())],
        'all_legal_spans':all1,'best_legal':max(all1,key=lambda x:x['probability'])},
        'length_constraint':{'start_probs':c,'end_probs':d,'all_legal_spans':all2,'max_length_2_spans':short,
        'best_unrestricted':max(all2,key=lambda x:x['probability']),'best_max_length_2':max(short,key=lambda x:x['probability']),
        'valid_joint_mass':z,'conditioned_legal_joint':[dict(x,conditioned_probability=x['probability']/z) for x in all2],
        'gold':[1,2],'independent_CE':-math.log(c[1]*d[2]),'conditional_legal_CE':-math.log(c[1]*d[2]/z)}}
def conditional_end_example():
    start=np.array([.55,.4,.05]);end=np.array([[.2,.3,.5],[0,.99,.01],[0,0,1.]])
    joint=start[:,None]*end;best=np.unravel_index(joint.argmax(),joint.shape)
    gs=int(start.argmax());ge=int(end[gs].argmax())
    return {'start_probs':start,'end_given_start':end,'joint':joint,
            'greedy':[gs,ge],'greedy_probability':joint[gs,ge],
            'joint_best':best,'joint_best_probability':joint[best]}
def f1_example():
    rows=[]
    for label,p,g in [('repeated_tokens',list('哈哈哈'),list('哈哈')),
                      ('partial_answer',list('GAI'),list('GAI和PG ONE')),
                      ('wrong_order',list('國英'),list('英國'))]:
        common=sum((Counter(p)&Counter(g)).values())
        rows.append({'case':label,'prediction_tokens':p,'gold_tokens':g,'overlap':common,
                     'precision':common/len(p),'recall':common/len(g),'F1':bag_f1(p,g),'exact_match':p==g})
    return {'examples':rows,'tokenization_changes_score':{'prediction':'GAI','gold':'GAI和PG ONE',
        'character_F1':bag_f1(list('GAI'),list('GAI和PG ONE')),'whitespace_F1':bag_f1('GAI'.split(),'GAI和PG ONE'.split()),
        'word_tokens_gold':['GAI','和','PG ONE'],'word_F1':bag_f1(['GAI'],['GAI','和','PG ONE'])},
        'same_text_different_occurrence':{'predicted_positions':[0,1],'gold_positions':[4,5],
        'text_F1':bag_f1(list('英國'),list('英國')),'position_F1':bag_f1([0,1],[4,5])}}
def macro_and_references_example():
    p=['a']*100;g=['a']*100
    one=[bag_f1(p,g),bag_f1(['b'],['c'])]
    pred=list('英國');golds=[list('英國政府'),list('英國')];scores=[bag_f1(pred,g) for g in golds]
    return {'per_question_F1':one,'macro_F1':sum(one)/len(one),'micro_F1':200/202,
            'multi_reference':{'prediction':pred,'references':golds,'F1_each':scores,'F1_max':max(scores)}}

def teacher_forcing_example():
    vocab=['英','國','<EOS>','法','<UNK>']
    logits=np.array([[2.,0.,-1.,1.,-.5],[0.,2.,-.3,.6,-1.],[-.5,0.,1.5,.2,-1.]])
    target=[0,1,2];prob=softmax(logits,axis=1);per_token=-np.log(prob[np.arange(3),target])
    grad=prob.copy();grad[np.arange(3),target]-=1
    padded_nll=np.array([[.3,.7,0.,0.],[1.1,.4,.9,.8]]);mask=np.array([[1,1,0,0],[1,1,1,1]])
    return {'vocab':vocab,'decoder_inputs':['<BOS>','英','國'],'targets':['英','國','<EOS>'],
            'logits':logits,'probabilities':prob,'per_token_nll':per_token,'sequence_nll':per_token.sum(),
            'mean_token_nll':per_token.mean(),'sequence_probability':np.exp(-per_token.sum()),
            'per_token_loss_logit_gradient':grad,'perplexity':np.exp(per_token.mean()),
            'padding_reduction':{'nll':padded_nll,'mask':mask,'valid_tokens':int(mask.sum()),
             'token_mean':float((padded_nll*mask).sum()/mask.sum()),
             'mean_of_sequence_means':float(np.mean((padded_nll*mask).sum(1)/mask.sum(1)))}}
def window_example():
    context='甲乙丙丁戊己庚辛壬癸';width=5;stride=3
    starts=list(range(0,len(context)-width+1,stride))
    if starts[-1]!=len(context)-width:starts.append(len(context)-width)
    astart=4;aend=5;windows=[]
    for s in starts:
        inside=s<=astart and aend<s+width
        windows.append({'global_start':s,'text':context[s:s+width],'contains_full_answer':inside,
                        'local_answer':([astart-s,aend-s] if inside else None)})
    return {'context':context,'answer':'戊己','global_answer':[astart,aend],'width':width,'stride':stride,
            'windows':windows,'selected_window_start':3,'local_prediction':[1,2],'global_prediction':[4,5],
            'reconstructed_answer':context[3+1:3+2+1],'guaranteed_contained_span_length':width-stride+1}
def vocabulary_example():
    train=['英國製造','法國設計','哪一國'];letters=sorted(set(''.join(train)))
    vocab={'<PAD>':0,'<UNK>':1,**{c:i+2 for i,c in enumerate(letters)}}
    text='芬國製造';ids=[vocab.get(c,1) for c in text]
    return {'training_texts':train,'vocabulary':vocab,'new_context':text,'ids':ids,
            'unknown_positions':[i for i,c in enumerate(text) if c not in vocab],
            'pointer_prediction':[0,1],'copied_answer':text[0:2],
            'candidate_counts':[{'context_length':n,'all_nonempty_contiguous_spans':n*(n+1)//2,
                                 'spans_maxlen30':sum(min(30,n-s) for s in range(n))} for n in [4,10,320]]}
def dataset_example(root):
    result={}
    for name in ['train','test']:
        data=json.loads((root/'sources/data/ml2017-fall-final-qa'/f'{name}-v1.1.json').read_text(encoding='utf-8'))
        pars=[p for a in data['data'] for p in a['paragraphs']]
        qs=[q for p in pars for q in p['qas']];bad=[];answer_count=0;repeated=0
        for p in pars:
            for q in p['qas']:
                for a in q.get('answers',[]):
                    answer_count+=1;s=a['answer_start'];t=a['text']
                    if p['context'][s:s+len(t)]!=t:bad.append(q['id'])
                    if len(all_occurrences(p['context'],t))>1:repeated+=1
        result[name]={'version':data['version'],'articles':len(data['data']),'paragraphs':len(pars),
                      'questions':len(qs),'answers':answer_count,'offset_mismatches':bad,
                      'annotations_whose_text_occurs_more_than_once':repeated}
    return result
def main():
    root=Path(__file__).resolve().parent.parent
    groups={'offsets':offset_example(),'unicode_units':unicode_example(),'masked_softmax':masked_example(),
      'attention':attention_example(),'attention_over_attention':aoa_example(),'shared_pointer_gradient':shared_pointer_example(),
      'span_decoding':span_decoding_example(),'conditional_end':conditional_end_example(),'f1':f1_example(),
      'macro_and_references':macro_and_references_example(),'teacher_forcing':teacher_forcing_example(),
      'windows':window_example(),'vocabulary':vocabulary_example(),'dataset':dataset_example(root)}
    OUT.mkdir(parents=True,exist_ok=True)
    result={'kind':'authored teaching calculations, not official competition scores',
      'float_dtype':'float64','groups':serial(groups)}
    (OUT/'numeric.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'groups':len(groups),'pointer_parameter_count':groups['shared_pointer_gradient']['parameter_count'],
      'gradient_max_error':groups['shared_pointer_gradient']['max_gradient_error'],'dataset':groups['dataset']},ensure_ascii=False))
if __name__=='__main__':main()
