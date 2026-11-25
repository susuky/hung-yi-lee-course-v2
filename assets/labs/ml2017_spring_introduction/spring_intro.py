"""Two short calculations attached to the 2017 Spring introduction."""
import argparse,json
from pathlib import Path
def calculate(inputs):
    hw=inputs['homework_scores']
    parts=[0.1*x for x in hw]
    project_part=0.4*inputs['project_score']
    loss=inputs['quadratic'];center=loss['center'];w0=loss['initial'];steps=loss['steps']
    trajectories=[]
    for rate in loss['learning_rates']:
        w=w0;rows=[]
        for t in range(steps+1):
            gradient=2*(w-center)
            rows.append({'step':t,'w':w,'loss':(w-center)**2,'gradient':gradient,
                         'closed_form_w':center+(w0-center)*(1-2*rate)**t})
            if t<steps:w=w-rate*gradient
        trajectories.append({'learning_rate':rate,'error_multiplier':1-2*rate,'rows':rows})
    return {'grade':{'homework_contributions':parts,'homework_total':sum(parts),
                     'project_contribution':project_part,'weighted_total':sum(parts)+project_part},
            'quadratic':trajectories}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    inputs=json.loads(args.input.read_text(encoding='utf-8'))
    result=calculate(inputs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
