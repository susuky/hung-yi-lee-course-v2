"""Arithmetic illustrations for the original ML2019 grading and Kaggle slides.
B=0 and R=1 transcribe the two colours in the original examples.
Custom inputs are separate teaching examples.
"""
from pathlib import Path
from decimal import Decimal
import json,argparse
D=lambda x:Decimal(str(x))
def accuracy(truth,prediction):
 if prediction is None:return None
 correct=sum(a==b for a,b in zip(truth,prediction))
 return {'correct':correct,'total':len(truth),'accuracy':correct/len(truth),'matches':[a==b for a,b in zip(truth,prediction)]}
def split_example(a):
 public=accuracy(a['truth_public'],a['prediction_public']);private=accuracy(a['truth_private'],a['prediction_private'])
 return {'public':public,'private':private,'combined':{'correct':public['correct']+private['correct'],'total':public['total']+private['total'],'accuracy':(public['correct']+private['correct'])/(public['total']+private['total'])}}
def selection(a):
 rows=[]
 for i,c in enumerate(a['candidates']):
  rows.append({'index':i,'name':c['name'],'public':accuracy(a['truth_public'],c['public']),'private':accuracy(a['truth_private'],c['private'])})
 chosen=sorted(range(len(rows)),key=lambda i:(-rows[i]['public']['accuracy'],i))[:2]
 def evaluate(indices):
  scored=[rows[i]for i in indices]
  winner=max(scored,key=lambda r:r['private']['accuracy']) if all(r['private']is not None for r in scored) else None
  return {'indices':indices,'names':[r['name']for r in scored],'private_scores':[r['private']['accuracy']if r['private']else None for r in scored],'winner':winner['name'] if winner else None,'final_private_accuracy':winner['private']['accuracy'] if winner else None}
 return {'candidates':rows,'default_selection':evaluate(chosen),'manual_selection':evaluate(a['manual_selection'])}
def homework_points(a):
 competition=sum(D(v)for v in a['five_conditions'])
 report=D(a['report_raw_score'])*D('.05')
 return {'conditions':a['five_conditions'],'competition_course_points':float(competition),'report_course_points':float(report),'course_points_before_bonus':float(competition+report),'homework_raw_score_before_bonus':float(10*(competition+report))}
def course_grade(a):
 rows=[dict(number=i+1,**homework_points(x))for i,x in enumerate(a['homework'])]
 total=sum(D(x['course_points_before_bonus'])for x in rows)
 final=D(a['final_raw_score'])*D('.2');bonus=D(a['awarded_bonus_course_points'])
 return {'homework':rows,'homework_course_points':float(total),'final_raw_score':a['final_raw_score'],'final_course_points':float(final),'awarded_bonus_course_points':float(bonus),'grade_before_bonus':float(total+final),'grade_after_awarded_bonus':float(total+final+bonus)}
def run(a):return {'split_example':split_example(a['split_example']),'selection':selection(a['selection']),'single_homework':homework_points(a['single_homework']),'course_grade':course_grade(a['course_grade'])}
def plots(result,directory,prefix):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 rows=result['selection']['candidates'];xs=list(range(len(rows)))
 fig,ax=plt.subplots(figsize=(7,4))
 ax.bar([x-.18 for x in xs],[r['public']['accuracy']for r in rows],width=.36,color='#496d96',label='public')
 ax.bar([x+.18 for x in xs if rows[x]['private']is not None],[r['private']['accuracy']for r in rows if r['private']is not None],width=.36,color='#008b8b',label='private')
 for i,row in enumerate(rows):
  if row['private']is None:ax.text(i+.18,.05,'not shown\nin slide',ha='center',va='bottom',fontsize=9)
 ax.set_xticks(xs);ax.set_xticklabels([r['name']for r in rows]);ax.set(xlim=(-.6,len(rows)-.4),ylim=(0,1.15),ylabel='Accuracy')
 ax.legend(loc='upper center',ncol=2,frameon=False);ax.grid(axis='y',alpha=.15);fig.tight_layout();fig.savefig(directory/(prefix+'-selection.png'),dpi=180);plt.close(fig)
 grade=result['course_grade'];rows=grade['homework'];ys=list(range(10))
 comp=[r['competition_course_points']for r in rows]+[0,0]
 report=[r['report_course_points']for r in rows]+[0,0]
 other=[0]*8+[grade['final_course_points'],grade['awarded_bonus_course_points']]
 fig,ax=plt.subplots(figsize=(7,5))
 ax.barh(ys,comp,label='competition',color='#496d96')
 ax.barh(ys,report,left=comp,label='report',color='#e29b40')
 ax.barh(ys,other,left=[a+b for a,b in zip(comp,report)],label='final / awarded bonus',color='#008b8b')
 ax.set_yticks(ys);ax.set_yticklabels([f'HW{i}'for i in range(1,9)]+['final','bonus']);ax.invert_yaxis();ax.set_xlabel('Course percentage points')
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,fontsize=9);ax.grid(axis='x',alpha=.15)
 fig.tight_layout();fig.savefig(directory/(prefix+'-grade.png'),dpi=180);plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 args=p.parse_args();a=json.loads(args.input.read_text(encoding='utf-8'));r=run(a);args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'input':str(args.input),'output':str(args.output),'grade':r['course_grade']['grade_after_awarded_bonus']},ensure_ascii=False))
