from lesson_common import *
import sys
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
sys.path.insert(0,str(LAB))
from cascaded_pit_display import make_worked
config=json.loads((LAB/'cascaded_pit/inputs-default.json').read_text())
values=json.loads((LAB/'cascaded_pit/results-default.json').read_text())
rows=make_worked(config,values)
for x in rows:
    x.update({'id':'worked-'+x['group'].lower(),'example_group':x['group'],
              'source_refs':[{'source':'pit-icassp2020','page':p} for p in x.pop('pages')]})
save(f'sources/notes/{P}-pit-worked-problems.json',rows)
print(json.dumps({'worked':len(rows),'tables':sum((x['prompt']+x['answer']).count('<tbody>') for x in rows)},ensure_ascii=False))
