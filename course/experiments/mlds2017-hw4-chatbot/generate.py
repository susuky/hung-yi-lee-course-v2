"""Original HW4 three-argument interface, using the lesson's modern PyTorch weights."""
import argparse,json
from pathlib import Path
import torch
from core import ROOT,load_model,batch,decode,display_sentence
from prepare import tokens
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['S2S','RL','BEST'])
    ap.add_argument('input_file')
    ap.add_argument('output_file')
    args=ap.parse_args()
    torch.set_num_threads(2)
    mode=args.mode
    if mode=='BEST':
        mode=json.loads((ROOT/'outputs/results.json').read_text(encoding='utf-8'))['selection']['BEST']
    model,checkpoint=load_model(ROOT/'outputs'/f'{mode.lower()}.pt')
    lines=Path(args.input_file).read_text(encoding='utf-8').splitlines()
    pairs=[{'input':line,'reply':'','input_tokens':tokens(line)[:12],'reply_tokens':[]} for line in lines]
    outputs=[]
    with torch.no_grad():
        for i in range(0,len(pairs),64):
            x,l,_=batch(pairs[i:i+64],checkpoint['vocab'])
            ids,_,_=model.generate(x,l)
            outputs.extend(display_sentence(decode(seq,checkpoint['vocab'])) for seq in ids)
    Path(args.output_file).write_text('\n'.join(outputs)+'\n',encoding='utf-8')
    print(json.dumps({'requested_mode':args.mode,'checkpoint_mode':mode,'input_lines':len(lines),'output_lines':len(outputs),'output_file':args.output_file},ensure_ascii=False))
if __name__=='__main__': main()
