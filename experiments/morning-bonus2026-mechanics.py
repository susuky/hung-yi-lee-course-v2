"""Small reproducible calculations for the Teaching Monster lesson.
Run with the project's .venv Python. No external service is called.
"""
from pathlib import Path
import ast,json,os,math
from datetime import datetime,timedelta,timezone
from fractions import Fraction
from typing import Any,Dict,List,Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'sources/code/morning-bonus2026/TeachingMonster-released-main'
OUT=ROOT/'experiments/output/morning-bonus2026'
FIG=ROOT/'assets/diagrams/morning-bonus2026'
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname='C:/Windows/Fonts/msjh.ttc')
plt.rcParams['font.family']=font.get_name()
plt.rcParams['axes.unicode_minus']=False
def official_nodes(relative,names):
    tree=ast.parse((BASE/relative).read_text(encoding='utf-8'))
    return ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names],type_ignores=[])
# Execute only the official pure subtitle functions, without starting its server.
ns={'os':os}
exec(compile(official_nodes('src/server.py',{'format_srt_time','generate_srt_subtitle'}),'official_subtitle_functions','exec'),ns)
scripts=['The first slide ends here.','The second slide begins here.']
word_timings=[[(0.0,1.0),(1.2,3.6)],[(0.0,1.2),(1.4,4.1)]]
audio_lengths=[4.2,4.5]
srt=OUT/'official-timing-example.srt'
ns['generate_srt_subtitle'](scripts,word_timings,str(srt))
word_ends=[max(end for _,end in row) for row in word_timings]
video_starts=[0,audio_lengths[0]]
subtitle_starts=[0,word_ends[0]]
timing={'audio_seconds':audio_lengths,'last_word_seconds':word_ends,
        'video_page_starts':video_starts,'official_subtitle_page_starts':subtitle_starts,
        'second_page_early_seconds':round(video_starts[1]-subtitle_starts[1],6),
        'actual_official_srt':srt.read_text(encoding='utf-8'),
        'aligned_subtitle_page_starts':video_starts,
        'aligned_subtitle_page_ends':[word_ends[0],video_starts[1]+word_ends[1]]}
# Run the official ID-to-script join with fixed structured model outputs.
wns={'os':os,'json':json,'Any':Any,'Dict':Dict,'List':List,'Tuple':Tuple,'GeminiClient':object}
exec(compile(official_nodes('src/outline/wrapper.py',{'Wrapper_PPT'}),'official_wrapper_class','exec'),wns)
wrapper=object.__new__(wns['Wrapper_PPT']);wrapper.is_loaded=True
fixed_specs={'slide10':{'label':'tenth'},'slide2':{'label':'second'},'slide1':{'label':'first'}}
fixed_scripts={'slide1':'First narration.','slide10':'Tenth narration.'}
wrapper.generate_slide_specs=lambda outline:fixed_specs
wrapper.generate_slide_scripts=lambda specs:fixed_scripts
joined_specs,joined_scripts=wrapper.run('Fixed data: first, second, tenth slide.')
join={'input_ids':list(fixed_specs),'output_labels':[x['label'] for x in joined_specs],
      'output_scripts':joined_scripts,'method':'official Wrapper_PPT.run; structured model outputs supplied as fixed dictionaries'}
# Course points are divided within a team; take the best individual result.
teams=[{'team':'participation','team_points':2,'members':4},
       {'team':'top30','team_points':10,'members':2},
       {'team':'finalist','team_points':20,'members':5}]
for t in teams:t['individual_points']=float(Fraction(t['team_points'],t['members']))
grade={'teams':teams,'selected_individual_points':max(t['individual_points'] for t in teams),
       'solo_champion':30.0,'note':'Teaching examples use course-registered members.'}
aoe=timezone(timedelta(hours=-12));tw=timezone(timedelta(hours=8))
deadline=datetime(2026,5,15,0,0,0,tzinfo=aoe)
timezones={'homepage_aoe':deadline.isoformat(),'taiwan':deadline.astimezone(tw).isoformat(),'offset_hours':20,'rules_body_taiwan':datetime(2026,5,15,23,59,59,tzinfo=aoe).astimezone(tw).isoformat(),'workshop_taiwan_start':datetime(2026,6,25,18,0,tzinfo=aoe).astimezone(tw).isoformat(),'workshop_taiwan_end':datetime(2026,6,25,20,0,tzinfo=aoe).astimezone(tw).isoformat()}
diagnostic=[{'hours':x,'two_x_plus_five':2*x+5,'three_x_plus_one':3*x+1} for x in [0,2,4]]
report={'timing':timing,'page_join':join,'course_bonus':grade,'timezones':timezones,'diagnostic_points':diagnostic,'first_actual_clip_seconds':math.ceil((14.6045+0.35)*24)/24}
(OUT/'mechanics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
# Exact timeline of the constructed two-slide example.
fig,ax=plt.subplots(figsize=(11,4.6),dpi=160)
blue='#275ba7';orange='#d57121';light='#d9e1ec'
for j,(start,length) in enumerate(zip(video_starts,audio_lengths)):
    ax.barh(2,length,left=start,height=.48,color=blue if j==0 else orange,alpha=.9)
    ax.text(start+length/2,2,'第 '+str(j+1)+' 頁',ha='center',va='center',color='white',fontsize=12)
for j,(start,length) in enumerate(zip(subtitle_starts,word_ends)):
    ax.barh(1,length,left=start,height=.48,color=blue if j==0 else orange,alpha=.65)
for j,(start,length) in enumerate(zip(video_starts,word_ends)):
    ax.barh(0,length,left=start,height=.48,color=blue if j==0 else orange,alpha=.65)
ax.axvline(3.6,color='#b22f3a',linestyle='--',linewidth=1)
ax.axvline(4.2,color='#17304d',linestyle=':',linewidth=1)
ax.annotate('',xy=(3.6,1.5),xytext=(4.2,1.5),arrowprops={'arrowstyle':'<->','color':'#b22f3a'})
ax.text(3.9,1.66,'提早 0.6 秒',ha='center',fontsize=11,color='#b22f3a')
ax.set_yticks([0,1,2],['共用音檔長度的字幕','baseline 字幕','影片換頁'])
ax.set_xticks([0,3.6,4.2,7.7,8.3,8.7]);ax.set_xlim(0,9.1);ax.set_xlabel('秒')
ax.set_ylim(-.6,2.65);ax.grid(axis='x',alpha=.15)
ax.set_title('第一頁音檔 4.2 秒，最後一字在 3.6 秒結束',loc='left',pad=16,fontsize=14)
for side in ['top','right','left']:ax.spines[side].set_visible(False)
fig.tight_layout();fig.savefig(FIG/'subtitle-timebase.png',facecolor='white');plt.close(fig)
print(json.dumps(report,ensure_ascii=False,indent=2))
