import sys
from lesson_common import *
from worsewer_lesson import LID, PAPER
sys.path.insert(0,str(ROOT/'assets/labs/conference_asr_separation_2020'))
from worsewer_display import PROMPTS,ANSWERS,TITLES

base=ROOT/'assets/labs/conference_asr_separation_2020/worsewer'
c=json.loads((base/'inputs-default.json').read_text())
r=json.loads((base/'results-default.json').read_text())
links={'W01':'wer-dynamic-program','W02':'bleu-brevity-and-geometric-mean','W03':'full-cosine-gradient',
       'W04':'temperature-and-bounded-logits','W05':'source-state-receives-two-gradients','W06':'csls-neighbor-correction'}
refs={
 'W01':[{'source':'video-OybkIdSNKSc','seconds':100},{'source':PAPER,'page':4}],
 'W02':[{'source':'bleu-acl2002','page':2},{'source':'bleu-acl2002','page':3},{'source':'bleu-acl2002','page':5}],
 'W03':[{'source':PAPER,'page':2},{'source':PAPER,'page':3}],
 'W04':[{'source':PAPER,'page':2},{'source':PAPER,'page':3}],
 'W05':[{'source':PAPER,'page':2},{'source':'video-OybkIdSNKSc','seconds':286}],
 'W06':[{'source':PAPER,'page':4},{'source':'muse-iclr2018','page':3},{'source':'muse-iclr2018','page':4}],
}
worked=[]
for group in c:
    worked.append({'id':'worked-'+group.lower(),'title':group+'：'+TITLES[group],
                   'prompt':PROMPTS[group](c[group]),'answer':ANSWERS[group](c[group],r[group]),
                   'section_id':links[group],'source_refs':refs[group],'example_group':group})
save(f'sources/notes/{P}-worsewer-worked-problems.json',worked)
print(json.dumps({'worked':len(worked),'tables':sum((w['prompt']+w['answer']).count('<table>') for w in worked)},ensure_ascii=False))
