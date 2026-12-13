"""Read fixed checkpoints and contrast paired/rotated/zeroed audio; no training."""
from pathlib import Path
import json, numpy as np, torch
import train_models as tm
BASE=Path(__file__).resolve().parent
def run():
 torch.set_num_threads(4);c=tm.Corpus()
 report={'definition':{'rotated':'Cycle audio IDs within each gold-caption character-count group; candidate texts and answer indices stay fixed.','zero':'Set the normalized audio feature sequence to zero, preserving original true sequence lengths.','selection':'Original fixed validation-accuracy checkpoint choice remains unchanged.'},'models':{},'greedy':{},'case_groups':{}}
 for mode in ['seq2seq','dual']:
  out=BASE/f'training-{mode}';by={}
  for name in ['best','last']:
   save=torch.load(out/f'{name}.pt',map_location='cpu',weights_only=False)
   m=tm.make_model(mode,len(c.vocab));m.load_state_dict(save['model']);m.eval()
   original=tm.jload(out/f'{name}-test-predictions.json')
   rotated=tm.evaluate(m,mode,c,c.candidates['test'],rotated=True)
   tm.jsave(out/f'diagnostic-{name}-test-rotated.json',rotated)
   zerop=[]
   for start in range(0,512,64):
    exs=c.candidates['test'][start:start+64];ids=[x['audio_id'] for x in exs]
    x,lens=c.audio(ids);x.zero_()
    with torch.no_grad():scores,detail=m.scores(x,lens,[c.tokens(x['candidate_ids']) for x in exs])
    for ex,s in zip(exs,scores.tolist()):
     pred=int(np.argmax(s))
     zerop.append({'audio_id':ex['audio_id'],'input_kind':'zero_normalized_audio',
      'candidate_ids':ex['candidate_ids'],'answer':ex['answer'],'scores':s,'prediction':pred,'correct':pred==ex['answer']})
   zero={'rows':len(zerop),'correct':sum(x['correct'] for x in zerop),'predictions':zerop}
   zero['accuracy']=zero['correct']/zero['rows'];tm.jsave(out/f'diagnostic-{name}-test-zero.json',zero)
   os=np.array([x['scores'] for x in original['predictions']]);rs=np.array([x['scores'] for x in rotated['predictions']]);zs=np.array([x['scores'] for x in zerop])
   row={'step':save['step'],'rows':512,'ordinary_correct':original['correct'],'ordinary_accuracy':original['accuracy'],
        'rotated_correct':rotated['correct'],'rotated_accuracy':rotated['accuracy'],'zero_correct':zero['correct'],'zero_accuracy':zero['accuracy'],
        'changed_predictions_rotated':sum(a['prediction']!=b['prediction'] for a,b in zip(original['predictions'],rotated['predictions'])),
        'changed_predictions_zero':sum(a['prediction']!=b['prediction'] for a,b in zip(original['predictions'],zerop)),
        'score_mean_abs_difference_rotated':float(abs(os-rs).mean()),'score_max_abs_difference_rotated':float(abs(os-rs).max()),
        'score_mean_abs_difference_zero':float(abs(os-zs).mean()),'score_max_abs_difference_zero':float(abs(os-zs).max())}
   by[name]=row
   cases={}
   for label,condition in [('ordinary_right_rotated_wrong',lambda a,b:a['correct'] and not b['correct']),('ordinary_wrong_rotated_right',lambda a,b:not a['correct'] and b['correct']),('both_wrong',lambda a,b:not a['correct'] and not b['correct'])]:
    ids=[i for i,(a,b) in enumerate(zip(original['predictions'],rotated['predictions'])) if condition(a,b)]
    chosen=[]
    for j in ids[:2]:
     a,b=original['predictions'][j],rotated['predictions'][j]
     chosen.append({'row':j,'audio_id':a['audio_id'],'official_train_index':c.rows[a['audio_id']]['official_train_index'],
       'gold_text':c.rows[a['audio_id']]['text'],'rotated_audio_id':b['input_audio_id'],'rotated_audio_caption':c.rows[b['input_audio_id']]['text'],
       'candidate_texts':[c.rows[k]['text'] for k in a['candidate_ids']],'answer':a['answer'],
       'ordinary_scores':a['scores'],'rotated_scores':b['scores'],'ordinary_prediction':a['prediction'],'rotated_prediction':b['prediction']})
    cases[label]={'count':len(ids),'examples':chosen}
   report['case_groups'][f'{mode}-{name}']=cases
   if mode=='seq2seq':
    ids=c.splits['test'][:16];x,lens=c.audio(ids);gen=m.generate(x,lens)
    for i,r in zip(ids,gen):
     r.update(audio_id=i,gold=c.rows[i]['text'],decoded=''.join(c.vocab[t] for t in r['tokens'] if t!=tm.EOS))
    report['greedy'][name]=gen
    tm.jsave(out/f'diagnostic-{name}-greedy.json',gen)
  report['models'][mode]=by
 tm.jsave(BASE/'diagnostics.json',report)
 print(json.dumps({'models':report['models'],'last_greedy':[{'gold':x['gold'],'decoded':x['decoded'],'eos':x['ended_with_eos']} for x in report['greedy']['last']]},ensure_ascii=False),flush=True)
 return report
if __name__=='__main__':run()
