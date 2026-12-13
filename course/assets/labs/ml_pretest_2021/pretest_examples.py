from pathlib import Path
from fractions import Fraction
import json
def mean(xs):return float(sum(Fraction(str(x)) for x in xs)/len(xs))
def calculate(C):
 a=C['P01'];b=C['P02'];c=C['P03']
 one={'invited':a['invited'],'pretest_responses':a['pretest_responses'],'posttest_responses':a['posttest_responses'],'paired_responses':a['paired_responses'],'pretest_response_percent':100*a['pretest_responses']/a['invited'],'posttest_response_percent':100*a['posttest_responses']/a['invited'],'paired_percent_of_invited':100*a['paired_responses']/a['invited'],'paired_percent_of_pretest_responders':100*a['paired_responses']/a['pretest_responses']}
 rows=[{'id':i,'pre':x,'post':y,'point_change':y-x,'percentage_point_change':100*(y-x)/b['maximum_score']}for i,x,y in zip(b['ids'],b['pre'],b['post'])]
 two={'rows':rows,'N':len(rows),'pre_mean':mean(b['pre']),'post_mean':mean(b['post']),'mean_point_change':mean([x['point_change']for x in rows]),'mean_percentage_point_change':mean([x['percentage_point_change']for x in rows])}
 pairs=[{'id':i,'pre':x,'post':y,'point_change':y-x}for i,x,y in zip(c['ids'],c['pre'],c['post'])if y is not None]
 three={'all_pre_rows':[{'id':i,'pre':x,'post':y}for i,x,y in zip(c['ids'],c['pre'],c['post'])],'paired_rows':pairs,'pre_N':len(c['pre']),'post_N':len(pairs),'all_pre_mean':mean(c['pre']),'responders_pre_mean':mean([x['pre']for x in pairs]),'responders_post_mean':mean([x['post']for x in pairs]),'unpaired_difference':mean([x['post']for x in pairs])-mean(c['pre']),'paired_mean_change':mean([x['point_change']for x in pairs]),'post_response_percent':100*len(pairs)/len(c['pre'])}
 return {'P01':one,'P02':two,'P03':three}
if __name__=='__main__':
 p=Path(__file__).parent/'data'
 C=json.loads((p/'inputs.json').read_text(encoding='utf8'));R=calculate(C)
 (p/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps(R,ensure_ascii=False))
