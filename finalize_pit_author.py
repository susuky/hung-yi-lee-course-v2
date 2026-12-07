from pathlib import Path
from html.parser import HTMLParser
import json

ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
LID='interrupted-cascaded-pit-2020'
VID='RUhkc6ihyYI'
LAB='assets/labs/conference_asr_separation_2020'
def read(p): return json.loads((ROOT/p).read_text(encoding='utf-8'))
def save(p,x):
    q=ROOT/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

plots=[]
for mode in ['default','custom']:
    for name in ['assignment-costs','projection-waveforms','switch-counts','training-phases']:
        plots.append({'mode':mode,'path':f'{LAB}/cascaded_pit/figures/{mode}/{name}.png','native_read':True,
                      'status':'PASS','checked':['title and complete axes','labels and legends','all displayed values','uncropped figure boundary']})
save(f'sources/notes/{P}-pit-notebook-visual-review.json',{'status':'PASS','plots':plots,'native_plots_read':8,
    'additional_view':'The two custom assignment/training PNGs were copied from the actual Windows output and re-opened locally at 1200px to inspect all edges. Complete original PNGs are unchanged.',
    'notebook_tables':{'default':312,'custom':294},'findings':[]})

paths=set()
for name in ['lesson_common.py','pit_lesson.py','make_pit_inputs.py','make_pit_exercises.py','make_pit_worked.py','make_pit_notebooks.py','execute_pit_notebooks.py','assemble_pit.py','pit_math_width.py','finalize_pit_author.py']:
    paths.add(name)
for name in ['cascaded_pit.py','cascaded_pit_display.py','cascaded_pit_plots.py','cascaded-pit-equations.md','README-cascaded-pit.md']:
    paths.add(LAB+'/'+name)
for mode in ['default','custom']:
    for kind in ['inputs','results','results-notebook']:
        paths.add(f'{LAB}/cascaded_pit/{kind}-{mode}.json')
    paths.add('notebooks/'+LID+('-custom' if mode=='custom' else '')+'.ipynb')
paths.update(x['path'] for x in plots)
paths.add(f'sources/drafts/{LID}.json')
paths.add(f'assets/readers/{P}-sources.html')
paths.add(f'sources/video/{VID}.mp4')
paths.add(f'sources/frames/{VID}.json')
paths.update(x['path'] for x in read(f'sources/frames/{VID}.json')['frames'])
for kind in ['acquisition','stt','frames']:
    paths.add(f'sources/notes/20261123-remaining-channel-full-{VID}-{kind}.json')
paths.update(x['path'] for x in read(f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json')['clips'])
paths.add(f'sources/papers/{P}-pit-icassp2020.pdf')
paths.add(f'sources/text/{P}-pit-icassp2020.json')
paths.update(x['image'] for x in read(f'sources/text/{P}-pit-icassp2020.json'))
for kind in ['body','exercises','worked-problems','source-reading','source-cards','page-index','video-index','assembly','notebook-execution','author-math-widths','math-reflow','notebook-visual-review']:
    paths.add(f'sources/notes/{P}-pit-{kind}.json')
for i in range(1,6): paths.add(f'.qa/contact-sheets/{VID}-{i}.jpg')
save(f'sources/notes/{P}-pit-package-inputs.json',{'status':'AUTHOR_PATHS','paths':sorted(paths),'count':len(paths)})

handoff={'status':'AUTHOR_COMPLETE','lesson_id':LID,'draft':f'sources/drafts/{LID}.json',
    'body_sections':39,'total_sections':43,'figures':20,'mc':24,'option_explanations':96,'worked':6,'worked_tables':312,
    'source_cards_count':3,'pdf_pages':5,'own_reader_figures':42,'family_reader_figures':183,'original_video_seconds':712.295329,
    'notebooks':[f'notebooks/{LID}.ipynb',f'notebooks/{LID}-custom.ipynb'],'lab':LAB,
    'notebook_output':{'code_cells':20,'outputs':24,'inline_png':8,'html_tables':606,'numeric_values_compared':33430,'errors':[]},
    'source_cards':f'sources/notes/{P}-pit-source-cards.json','page_index':f'sources/notes/{P}-pit-page-index.json',
    'video_index':f'sources/notes/{P}-pit-video-index.json','source_reader':f'assets/readers/{P}-sources.html',
    'reports':{key:f'sources/notes/{P}-pit-{suffix}.json' for key,suffix in [('source_reading','source-reading'),('execution','notebook-execution'),('visual','notebook-visual-review'),('math_width','author-math-widths'),('reflow','math-reflow'),('dependencies','dependencies-review'),('assembly','assembly'),('package_inputs','package-inputs')]},
    'independent_review':{'content':'Assigned to root; full author draft is frozen.','numeric':'Six groups in both settings are frozen and assigned to the independent math reviewer.'},
    'windows_root':'D:/course-materials/learn_cs/李弘毅class','windows_execution_root':'C:/Users/hpisj/AppData/Local/Temp/hylee-conference-20261123',
    'executed_notebook_location':'Use the actual executed C/D notebooks. Local notebooks are generation templates.',
    'last_changes':['14採用原片幀、5張contacts、5頁全文原頁及2段gpt全文皆已讀。','原文TasNet-v2/8.8M與結尾口述Conv-TasNet逐句對照。','Fig.2的17.56/17.23精確歸到L=40。','三處公式等價分行；全部6式280px內容量寬PASS。','兩本Notebook共606中間表及8圖，均已實跑及逐圖閱讀。'],
    'next_video':'goav0eXKPwg','next_lesson':'meta-asr-2020'}
save(f'sources/notes/{P}-pit-author-handoff.json',handoff)
print('PIT_HANDOFF',len(paths),'dependencies')
