from pathlib import Path
import json, math
def compare():
    cases=[]
    for name,a,b in [('before',[.4,.6],[.1,.9]),('after',[.5,.5],[.4,.6])]:
        joint=.5*a[0]; marginal=.5*a[0]+.5*b[0]; posterior=joint/marginal
        cases.append(dict(name=name,observations=['x','other'],p_observation_given_A=a,p_observation_given_B=b,prior_A=.5,prior_B=.5,correct_joint=joint,correct_posterior=posterior,joint_nll=-math.log(joint),conditional_nll=-math.log(posterior)))
    return {'scope':'Hand-written normalized two-class/two-observation probability tables illustrating the lecture training-objective question; no HMM training is claimed.','cases':cases}
if __name__=='__main__':
    root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'experiments').is_dir() and (p/'sources').is_dir())
    result=compare()
    p=root/'experiments/output/ml2023-hw2/objective-example.json'
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
