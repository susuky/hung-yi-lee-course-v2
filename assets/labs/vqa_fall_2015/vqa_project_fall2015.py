"""Join the course's original question/choice examples and export teaching scores."""
from pathlib import Path
import argparse
import csv
import io
import json


def calculate(config):
    rows=[]
    choices={r['q_id']:r for r in config['choices']}
    scores={r['q_id']:r['scores'] for r in config['scores']}
    for question in config['questions']:
        qid=question['q_id'];candidate=choices[qid];score=scores[qid]
        index=max(range(len(score)),key=lambda i:score[i])
        rows.append({**question,'choices':candidate['choices'],'scores':score,
                     'selected_zero_based':index,'letter':chr(65+index),
                     'answer_text':candidate['choices'][index],
                     'original_training_answer':config['original_answers'][qid]})
    stream=io.StringIO(newline='');writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['q_id','ans'])
    for row in rows:writer.writerow([row['q_id'],row['letter']])
    positions=[]
    for r in config['relative_position_examples']:
        dx=r['square'][0]-r['cat'][0];dy=r['square'][1]-r['cat'][1]
        positions.append({**r,'relative_delta':[dx,dy],
                          'right_of_cat':dx>0,
                          'square_in_right_half':r['square'][0]>config['canvas_width']/2})
    return {'records':rows,'csv':stream.getvalue(),'relative_position_examples':positions,
            'score_provenance':'scores are explicitly supplied teaching inputs; questions/choices/answers are from the original project slides'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--csv',type=Path)
    a=parser.parse_args();out=calculate(json.loads(a.config.read_text(encoding='utf-8')))
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.csv:a.csv.write_text(out['csv'],encoding='utf-8')
    print(out['csv'])


if __name__=='__main__':main()
