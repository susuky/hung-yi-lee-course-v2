from pathlib import Path
ROOT=Path(__file__).resolve().parent
def add_arguments(parser):
    parser.add_argument("--pg_model",default=str(ROOT/"outputs/pg-reinforce.pt"))
    parser.add_argument("--dqn_model",default=str(ROOT/"outputs/dqn-lr-3e-4.pt"))
    parser.add_argument("--episodes",type=int,default=60)
    parser.add_argument("--steps",type=int,default=16000)
    return parser
