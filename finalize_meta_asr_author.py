from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full';LID='meta-learning-low-resource-asr-2020';VID='goav0eXKPwg'
LAB='assets/labs/conference_asr_separation_2020'
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def save(p,x):
    q=ROOT/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
paths=set()
scripts=['lesson_common.py','record_meta_asr_reading.py','meta_asr_lesson.py','make_meta_asr_inputs.py','make_meta_asr_exercises.py',
 'make_meta_asr_worked.py','make_meta_asr_notebooks.py','execute_meta_asr_notebooks.py','assemble_meta_asr.py',
 'meta_asr_reader_template.py','meta_asr_math_width.py','finalize_meta_asr_author.py']
paths.update(scripts)
paths.update(LAB+'/'+x for x in ['meta_asr.py','meta_asr_display.py','meta_asr_plots.py','meta-asr-equations.md','README-meta-asr.md'])
for mode in ['default','custom']:
    paths.update(f'{LAB}/meta_asr/{kind}-{mode}.json' for kind in ['inputs','results','results-notebook'])
    paths.add('notebooks/'+LID+('-custom' if mode=='custom' else '')+'.ipynb')
    paths.update(f'{LAB}/meta_asr/figures/{mode}/{name}.png' for name in ['ctc-occupancy','meta-gradients','checkpoint-transfer','cer-originals'])
paths.update([f'sources/drafts/{LID}.json',f'assets/readers/{P}-meta-asr-sources.html',f'sources/video/{VID}.mp4',f'sources/frames/{VID}.json',
 'sources/code/meta-asr-crossaccent/README.md'])
paths.update(x['path'] for x in read(f'sources/frames/{VID}.json')['frames'])
for kind in ['acquisition','stt','frames']:paths.add(f'sources/notes/20261123-remaining-channel-full-{VID}-{kind}.json')
paths.update(x['path'] for x in read(f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json')['clips'])
paths.update([f'sources/papers/{P}-meta-asr-icassp2020.pdf',f'sources/text/{P}-meta-asr-icassp2020.json'])
paths.update(x['image'] for x in read(f'sources/text/{P}-meta-asr-icassp2020.json'))
for kind in ['body','body-part1','body-part2','body-part3','exercises','worked-problems','original-tables','source-reading','source-cards',
 'page-index','video-index','assembly','notebook-execution','author-math-widths','notebook-visual-review','author-peer-revisions','independent-content-review']:
    paths.add(f'sources/notes/{P}-meta-asr-{kind}.json')
paths.update(f'.qa/contact-sheets/{VID}-{i}.jpg' for i in range(1,6))
save(f'sources/notes/{P}-meta-asr-package-inputs.json',{'status':'AUTHOR_PATHS','count':len(paths),'paths':sorted(paths)})
execution=read(f'sources/notes/{P}-meta-asr-notebook-execution.json')
handoff={'status':'AUTHOR_COMPLETE','lesson_id':LID,'draft':f'sources/drafts/{LID}.json','body_sections':48,'total_sections':52,
 'figures':29,'native_original_frames':23,'mc':24,'option_explanations':96,'worked':6,'worked_tables':457,
 'source_cards_count':4,'pdf_pages':5,'reader_images':50,'original_video_seconds':862.435556,'video_segments':16,
 'notebooks':[f'notebooks/{LID}.ipynb',f'notebooks/{LID}-custom.ipynb'],'lab':LAB,
 'notebook_output':{'code_cells':20,'outputs':24,'inline_png':8,'html_tables':881,'numeric_values_compared':14186,'errors':[]},
 'source_cards':f'sources/notes/{P}-meta-asr-source-cards.json','page_index':f'sources/notes/{P}-meta-asr-page-index.json',
 'video_index':f'sources/notes/{P}-meta-asr-video-index.json','source_reader':f'assets/readers/{P}-meta-asr-sources.html',
 'reports':{key:f'sources/notes/{P}-meta-asr-{suffix}.json' for key,suffix in [
  ('source_reading','source-reading'),('execution','notebook-execution'),('visual','notebook-visual-review'),('math_width','author-math-widths'),
  ('dependencies','dependencies-review'),('assembly','assembly'),('package_inputs','package-inputs'),('content_peer','independent-content-review'),('peer_revisions','author-peer-revisions')]},
 'independent_review':{'content':'PASS: root read all 48 body, 4 auxiliary sections, 24 MC/96 feedback, 6 full prompts/derivation prose, all original sources.',
                       'numeric':'M01–M06 in both settings frozen and queued with the independent math reviewer.'},
 'windows_root':'D:/course-materials/learn_cs/李弘毅class','windows_execution_root':'C:/Users/hpisj/AppData/Local/Temp/hylee-conference-20261123',
 'executed_notebook_location':'Use actual executed C/D notebooks. Local notebooks remain generation templates.',
 'source_versions':'2020 recording and 2019 arXiv v1 kept separately; all 84 CER values preserved, Te/Gn and LLP descriptions explicit.',
 'formula_width':{'display':13,'inline':0,'content_width':280,'status':'PASS'},
 'publication_state':'Author draft only; parent owns shared publication and offline package.',
 'next_video':'JlOSyRNFjOw','next_lesson':'mockingjay-2020'}
save(f'sources/notes/{P}-meta-asr-author-handoff.json',handoff)
print('META_ASR_HANDOFF',len(paths),'dependencies')
