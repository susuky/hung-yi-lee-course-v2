"""2021 / 2023 course scoring and the explicit 2023 HW1, HW3, HW4 rules."""
from decimal import Decimal
from pathlib import Path
import json

def D(x): return Decimal(str(x))
def grade(midterm, final, homework):
    rows=sorted(enumerate(map(D,homework),1),key=lambda x:(-x[1],x[0]))
    selected=rows[:5]
    parts={'midterm':D(midterm)*D('.35'),'final':D(final)*D('.35'),
           'homework':sum((v for _,v in selected),D(0))*D('.06')}
    return {'selected':[{'homework':i,'score':str(v)} for i,v in selected],
            'dropped':[{'homework':i,'score':str(v)} for i,v in rows[5:]],
            'parts':{k:str(v) for k,v in parts.items()},
            'total':str(sum(parts.values(),D(0)))}

def daily_rule(raw,days,format_multiplier):
    return str(D(0) if days>3 else D(raw)*D('.8')**days*D(format_multiplier))

def calculate(cfg):
    mid,fin,h=cfg['midterm'],cfg['final'],cfg['homework']
    index=cfg['changed_homework']-1
    curve=[]
    for score in range(101):
        changed=h.copy();changed[index]=score
        curve.append({'score':score,'total':grade(mid,fin,changed)['total']})
    base=grade(mid,fin,h)
    raw=cfg['penalty_raw_score']
    penalties=[{'late_days':d,
                'hw1_correct_format':daily_rule(raw,d,1),
                'hw1_format_issue':daily_rule(raw,d,'.9'),
                'hw3_accepted':d<=3,
                'hw3_correct_format':None if d>3 else daily_rule(raw,d,1),
                'hw3_format_issue':None if d>3 else daily_rule(raw,d,'.7')}
               for d in range(5)]
    hw4=[{'penalty_events':k,'score':str(D(raw)*D('.7')**k)} for k in range(4)]
    return {'year':cfg['year'],'input':cfg,'grade':base,'changed_homework_curve':curve,
            'penalties':penalties,'hw4_events':hw4,
            'score_sources':{'course':'LA2021 policy p2/p5; LA2023 policy p2/p5',
            'hw1':'LA_2023_HW1.pdf p25','hw3':'LA_2023_HW3.pdf p31',
            'hw4':'LA_2023_HW4.pdf p12'},
            'interpretation':'late_days and penalty_events are explicitly supplied counts. HW2 says 20% deduction per day without an explicit arithmetic formula; this program calculates only the three rules whose multipliers are written in the original slides.'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output')
    a=p.parse_args();cfg=json.loads(Path(a.input).read_text(encoding='utf-8'))
    out=calculate(cfg);Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':a.output,'grade':out['grade'],'penalties':out['penalties'],'hw4_events':out['hw4_events']},ensure_ascii=False))
