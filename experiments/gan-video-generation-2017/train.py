import argparse,json
from core import train_comparison
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=3000);p.add_argument('--seed',type=int,default=2017);p.add_argument('--output',default='results/reference');a=p.parse_args();print(json.dumps(train_comparison(a.output,a.steps,a.seed),ensure_ascii=False),flush=True)
