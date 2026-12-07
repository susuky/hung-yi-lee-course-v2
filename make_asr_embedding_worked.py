from lesson_common import *
import sys
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
sys.path.insert(0,str(LAB))
from asr_embedding_display import make_worked
C=json.loads((LAB/'asr-embedding/inputs-default.json').read_text())
R=json.loads((LAB/'asr-embedding/results-default.json').read_text())
rows=make_worked(C,R)
for x in rows:
    x.update({'id':'worked-'+x['group'].lower(),'example_group':x['group'],
              'source_refs':[{'source':'asr-embedding-icassp2020','page':n} for n in x.pop('pages')]})
save(f'sources/notes/{P}-asr-embedding-worked-problems.json',rows)
print(json.dumps({'worked':len(rows),'tables':sum((x['prompt']+x['answer']).count('<tbody>') for x in rows)},ensure_ascii=False))
