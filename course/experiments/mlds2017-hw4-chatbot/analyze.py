"""Compare real outputs with constant-response and shuffled-input controls."""
import copy,json,random,time
from pathlib import Path
import torch
from core import ROOT,load_data,load_model,evaluate,bleu2,batch,decode,display_sentence
from prepare import tokens
def main():
    torch.set_num_threads(2)
    data=load_data();r=json.loads((ROOT/'outputs/results.json').read_text())
    test=data['splits']['test']
    # Shift input positions while preserving the target/reference order.
    shuffled=copy.deepcopy(test)
    for i,p in enumerate(shuffled):
        other=test[(i+31)%len(test)]
        p['input']=other['input'];p['input_tokens']=other['input_tokens']
    result={'constant_replies':[],'shuffled_input_offset':31,'original_reference_order_preserved':True,'models':{}}
    for sentence in ["i don't know.","yes.","what?","i don't know. i don't know."]:
        hyp=tokens(sentence)
        result['constant_replies'].append({'sentence':sentence,'test_mean_sentence_bleu2':sum(bleu2(hyp,p['reply_tokens']) for p in test)/len(test),'tokens':len(hyp)})
    for mode in ['s2s','rl','s2s-last','rl-last']:
        m,obj=load_model(ROOT/'outputs'/f'{mode}.pt')
        original=evaluate(m,test,obj['vocab']);changed=evaluate(m,shuffled,obj['vocab'])
        unchanged=sum(a['hypothesis']==b['hypothesis'] for a,b in zip(original['outputs'],changed['outputs']))
        result['models'][mode]={'checkpoint':obj['extra'],'original':original,'shuffled':changed,'identical_reply_count':unchanged,'changed_reply_count':len(test)-unchanged,'shuffled_minus_original_nll':changed['metrics']['token_nll']-original['metrics']['token_nll']}
    p=ROOT/'outputs/input-controls.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'constant_replies':result['constant_replies'],'models':{k:{'original':v['original']['metrics'],'shuffled':v['shuffled']['metrics'],'identical_reply_count':v['identical_reply_count'],'nll_delta':v['shuffled_minus_original_nll']} for k,v in result['models'].items()}},ensure_ascii=False))
if __name__=='__main__':main()
