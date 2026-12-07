import json
import torch
from core import ROOT,load_data,load_model,batch
def main():
    torch.set_num_threads(2)
    data=load_data();pair=data['splits']['test'][6]
    result={'input':pair['input'],'reference':pair['reply'],'input_id':pair['input_id'],'models':{}}
    for mode in ['s2s','rl','s2s-last']:
        model,obj=load_model(ROOT/'outputs'/f'{mode}.pt');vocab=obj['vocab']
        x,l,y=batch([pair],vocab)
        with torch.no_grad():ids,_,weights=model.generate(x,l)
        result['models'][mode]={'source_tokens':pair['input_tokens']+['<eos>'],'output_tokens':[vocab[int(i)] for i in ids[0]],'attention':weights[0].tolist()}
    (ROOT/'outputs/attention.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['input','reference','input_id']},ensure_ascii=False))
if __name__=='__main__':main()
