from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def paired_plot(C,R,path):
 rows=R['P02']['rows'];fig,ax=plt.subplots(figsize=(7.5,4.8),layout='constrained')
 for i,row in enumerate(rows):
  line,=ax.plot([0,1],[row['pre'],row['post']],'-o',label=row['id'])
  same=[x['id'] for x in rows if x['post']==row['post']]
  offset=(same.index(row['id'])-(len(same)-1)/2)*.34
  ax.text(1.025,row['post']+offset,row['id']+'  +'+str(row['point_change']),va='center',fontsize=10,color=line.get_color())
 ax.set(xticks=[0,1],xticklabels=['Pretest','Posttest'],xlim=(-.1,1.25),ylim=(0,C['P02']['maximum_score']),ylabel='Toy score / 10',title='The same five learners, measured twice')
 ax.spines[['top','right']].set_visible(False)
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig);return path
