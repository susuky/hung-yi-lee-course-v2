from pathlib import Path
from fractions import Fraction
import json,re,itertools,math

def number_groups(text):return re.findall(r'\d+',text)
def wrong_phone(text):
 nums=number_groups(text)
 first_two=''.join(re.findall(r'\d',text))[:2]
 return '.'.join([first_two]+nums[1:])
def intended_phone(text):return '.'.join(number_groups(text))
def edit_distance(a,b):
 prev=list(range(len(b)+1))
 for i,ca in enumerate(a,1):
  row=[i]
  for j,cb in enumerate(b,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
  prev=row
 return prev[-1]
def scores(correct,n=6):
 return {'all_example':str(Fraction(sum(x==n for x in correct),len(correct))),'average_example':str(Fraction(sum(correct),len(correct)*n))}
def pool(rows):return [max(math.tanh(row[i]) for row in rows) for i in range(len(rows[0]))]
observed=['+32-2-704-33','+44-118-909-3574','+90-212-326 5264','+44 118 909 3843']
assessment=['+386 1 5800 839','+1 617 225 2121','+91-2-704-33','+44-101-909-3574','+90-212-326 2586','+44 118 212 3843']
rows=[{'input':s,'target':intended_phone(s),'first_two_digits_rule':wrong_phone(s),'correct':intended_phone(s)==wrong_phone(s)}for s in observed+assessment]
states=[[0.2,-0.3,0.7],[-0.4,0.9,0.5],[0.1,0.2,-0.8]]
permutations=[pool(p) for p in itertools.permutations(states)]
result={
 'scope':'Teaching reproductions of the paper phone-country-code behavior, metric definitions, late-pooling commutativity, and observed-noise pruning. This small Python code has explicit regex semantics; it does not reproduce the inconsistent Alpha token in the printed appendix program.',
 'phone':rows,'phone_observed_correct':sum(x['correct'] for x in rows[:4]),'phone_assessment_correct':sum(x['correct'] for x in rows[4:]),
 'phone_assessment_scores':scores([sum(x['correct']for x in rows[4:])]),
 'metric_examples':{'six_and_zero':scores([6,0]),'five_and_five':scores([5,5])},
 'noisy_observed':{'correct_full':'jan','noisy_target':'jxn','partial':'ja','exact_prefix_survives':'jxn'.startswith('ja'),'edit_distance':edit_distance('jan','jxn'),'CER':str(Fraction(edit_distance('jan','jxn'),len('jxn')))},
 'late_pool':{'W':'identity matrix in this miniature','states':states,'pooled':permutations[0],'permutations':len(permutations),'max_absolute_change':max(abs(a-b)for p in permutations for a,b in zip(p,permutations[0]))},
 'training_arithmetic':{'minibatches':2000000,'programs_per_minibatch':128,'sampled_program_instances':2000000*128,'pairs_per_program':4,'sampled_IO_pairs':2000000*128*4},
 'original_email_row':{'input':'Emily Jacobnette','derived_program_output':'Emily.J@','printed_guest_p38_and_supp_p7':'Emily.B@'}
}
out=Path('assets/labs/ml2023-robustfill')
out.mkdir(parents=True,exist_ok=True)
(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
