from lesson_common import *
import sys
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
sys.path.insert(0,str(LAB))
from meta_asr_display import make_worked
c=json.loads((LAB/'meta_asr/inputs-default.json').read_text())
r=json.loads((LAB/'meta_asr/results-default.json').read_text())
rows=make_worked(c,r)
for x in rows:
    x.update({'id':'worked-'+x['group'].lower(),'example_group':x['group'],
              'source_refs':[{'source':'meta-asr-icassp2020','page':p} for p in x.pop('pages')]})
    if x['group']=='M06':x['source_refs'].append({'source':'video-goav0eXKPwg','seconds':660})
save(f'sources/notes/{P}-meta-asr-worked-problems.json',rows)
print(json.dumps({'worked':len(rows),'tables':sum((x['prompt']+x['answer']).count('<tbody>') for x in rows)},ensure_ascii=False))
