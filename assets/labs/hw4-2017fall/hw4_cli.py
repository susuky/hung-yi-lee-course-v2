"""Original two-file interfaces for the modern teaching reproduction."""
from pathlib import Path
import argparse, json, shutil
import sentiment_lab as lab
RUN=Path(__file__).resolve().parent/'submission-model'
def main():
 p=argparse.ArgumentParser()
 sub=p.add_subparsers(dest='action',required=True)
 t=sub.add_parser('train');t.add_argument('labeled');t.add_argument('unlabeled')
 t=sub.add_parser('test');t.add_argument('input');t.add_argument('output')
 args=p.parse_args();lab.OUT=RUN
 if args.action=='train':
  lab.prepare(Path(args.labeled).parent,labeled_path=args.labeled,unlabeled_path=args.unlabeled)
  for name in ['rnn-keep','rnn-drop','bow']:lab.train(name)
  for mode in ['semi','control']:lab.extend(mode)
  names=['rnn-keep','rnn-drop','rnn-semi','rnn-control']
  scores={n:lab.read_json(RUN/n/'results.json')['best']['splits']['valid']['accuracy'] for n in names}
  chosen=max(names,key=lambda n:scores[n])
  shutil.copyfile(RUN/chosen/'best.pt',RUN/'selected.pt')
  lab.write_json(RUN/'selection.json',{'criterion':'highest validation accuracy among RNN candidates; first tie retained','model':chosen,'scores':scores})
  print(json.dumps({'selected':chosen,'validation_accuracy':scores[chosen]}))
 else:lab.predict(RUN/'selected.pt',args.input,args.output)
if __name__=='__main__':main()
