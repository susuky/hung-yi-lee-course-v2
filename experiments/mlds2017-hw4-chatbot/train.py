"""Run supervised training and self-critical policy gradient on the same Cornell split."""
import argparse,copy,json,platform,random,time
from pathlib import Path
import torch
from core import ROOT,Seq2Seq,load_data,batch,decode,bleu2,evaluate,save_model,load_model
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--rl-steps',type=int,default=300)
    ap.add_argument('--output',default='outputs')
    args=ap.parse_args()
    torch.set_num_threads(2)
    random.seed(20170519);torch.manual_seed(20170519)
    data=load_data();vocab=data['vocab'];train=data['splits']['train'];dev=data['splits']['dev'];test=data['splits']['test']
    out=ROOT/args.output;out.mkdir(exist_ok=True)
    model=Seq2Seq(len(vocab))
    settings={'seed':20170519,'threads':2,'epochs':args.epochs,'supervised_batch':64,'supervised_lr':0.001,'rl_steps':args.rl_steps,'rl_batch':16,'rl_lr':0.0002,'rl_xent_coefficient':0.2,'gradient_clip':5.0,'max_generation_steps':13,'reward':'single-reference sentence BLEU-2, add-one for both orders, standard brevity penalty','baseline':'reward of greedy response from current model; detached','vocab':len(vocab),'parameters':sum(p.numel() for p in model.parameters()),'python':platform.python_version(),'torch':torch.__version__,'model':model.config}
    dump(out/'settings.json',settings)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    history=[];start=time.monotonic();best=-1.
    rng=random.Random(20170519)
    for epoch in range(1,args.epochs+1):
        model.train();order=list(range(len(train)));rng.shuffle(order);losses=[]
        for pos in range(0,len(order),64):
            ps=[train[i] for i in order[pos:pos+64]]
            x,l,y=batch(ps,vocab);loss=model.xent(x,l,y)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        result=evaluate(model,dev,vocab)
        row={'stage':'S2S','epoch':epoch,'train_batch_mean_xent':sum(losses)/len(losses),'seconds':time.monotonic()-start,**result['metrics']}
        history.append(row)
        if row['mean_sentence_bleu2']>best:
            best=row['mean_sentence_bleu2'];save_model(model,vocab,out/'s2s.pt',{'stage':'S2S','epoch':epoch,'dev_bleu2':best})
        dump(out/'history.json',history)
        print(json.dumps({k:row[k] for k in ['stage','epoch','train_batch_mean_xent','mean_sentence_bleu2','unique_replies','seconds']}),flush=True)
    last=evaluate(model,test,vocab);dump(out/'s2s-last-test.json',last)
    save_model(model,vocab,out/'s2s-last.pt',{'stage':'S2S_LAST','epoch':args.epochs})
    model,pretrained=load_model(out/'s2s.pt')
    s2s={'dev':evaluate(model,dev,vocab),'test':evaluate(model,test,vocab),'train_preview':evaluate(model,train[:128],vocab)}
    dump(out/'s2s-results.json',s2s)
    # Each RL run starts from the selected supervised checkpoint.
    torch.manual_seed(20170608)
    opt=torch.optim.Adam(model.parameters(),lr=0.0002)
    rlhistory=[];rlbest=-1.;rlbeststep=0
    for step in range(1,args.rl_steps+1):
        model.train();ps=[train[rng.randrange(len(train))] for _ in range(16)]
        x,l,y=batch(ps,vocab)
        with torch.no_grad():
            greedy,_,_=model.generate(x,l,sample=False)
            baseline=torch.tensor([bleu2(decode(ids,vocab),p['reply_tokens']) for ids,p in zip(greedy,ps)])
        sampled,logp,_=model.generate(x,l,sample=True)
        rewards=torch.tensor([bleu2(decode(ids,vocab),p['reply_tokens']) for ids,p in zip(sampled.detach(),ps)])
        advantage=(rewards-baseline).detach()
        policy_loss=-(advantage*logp).mean()
        xent=model.xent(x,l,y)
        loss=policy_loss+0.2*xent
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if step==1 or step%25==0 or step==args.rl_steps:
            result=evaluate(model,dev,vocab)
            row={'stage':'RL','step':step,'sample_reward':float(rewards.mean()),'greedy_baseline':float(baseline.mean()),'mean_advantage':float(advantage.mean()),'policy_loss':float(policy_loss.detach()),'xent':float(xent.detach()),'seconds':time.monotonic()-start,**result['metrics']}
            rlhistory.append(row)
            if row['mean_sentence_bleu2']>rlbest:
                rlbest=row['mean_sentence_bleu2'];rlbeststep=step;save_model(model,vocab,out/'rl.pt',{'stage':'RL','step':step,'dev_bleu2':rlbest})
            dump(out/'rl-history.json',rlhistory)
            print(json.dumps({k:row[k] for k in ['stage','step','sample_reward','mean_sentence_bleu2','unique_replies','seconds']}),flush=True)
    save_model(model,vocab,out/'rl-last.pt',{'stage':'RL_LAST','step':args.rl_steps})
    dump(out/'rl-last-test.json',evaluate(model,test,vocab))
    selected,rlobj=load_model(out/'rl.pt')
    rl={'dev':evaluate(selected,dev,vocab),'test':evaluate(selected,test,vocab),'train_preview':evaluate(selected,train[:128],vocab)}
    dump(out/'rl-results.json',rl)
    bestmode='RL' if rl['dev']['metrics']['mean_sentence_bleu2']>s2s['dev']['metrics']['mean_sentence_bleu2'] else 'S2S'
    results={'settings':settings,'elapsed_seconds':time.monotonic()-start,'selection':{'S2S':pretrained['extra'],'RL':rlobj['extra'],'BEST':bestmode,'criterion':'highest mean sentence BLEU-2 on 128 movie-disjoint development pairs; no test-set selection'},'S2S':s2s,'RL':rl,'history':history,'rl_history':rlhistory}
    dump(out/'results.json',results)
    print(json.dumps({'complete':True,'seconds':results['elapsed_seconds'],'selection':results['selection'],'test':{k:results[k]['test']['metrics'] for k in ['S2S','RL']}},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
