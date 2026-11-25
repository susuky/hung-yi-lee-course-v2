"""The original four-argument prediction contract, using the selected saved MF."""
import argparse,json
from reuse_models import submission,DEFAULT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('test_csv');parser.add_argument('output_csv')
    parser.add_argument('movies_csv');parser.add_argument('users_csv')
    parser.add_argument('--model',default=DEFAULT)
    parser.add_argument('--clip',action='store_true')
    a=parser.parse_args()
    print(json.dumps(submission(a.test_csv,a.output_csv,a.movies_csv,a.users_csv,a.model,a.clip),ensure_ascii=False))
if __name__=='__main__':main()
