"""CPU examples for the Agent context / collaboration / research lessons.
All schedules, token lengths and logs below are constructed teaching cases.
Run: python experiments/agent_context_workflow.py
"""
from pathlib import Path
import json
from statistics import mean,pstdev

OUT=Path(__file__).resolve().parent/'output'/'agent-context-workflow'

def context_budget():
    limits={'window':16000,'instructions':2500,'task':800,'recent_state':1200,'reserved_output':2000}
    available=limits['window']-sum(limits[k] for k in ['instructions','task','recent_state','reserved_output'])
    pieces=[
        {'name':'reproduction','tokens':900,'needed':True},
        {'name':'date_function','tokens':1700,'needed':True},
        {'name':'caller_and_timezone','tokens':2400,'needed':True},
        {'name':'relevant_api_contract','tokens':1600,'needed':True},
        {'name':'full_repository_history','tokens':12000,'needed':False},
    ]
    chosen=[p for p in pieces if p['needed']]
    return {'assumed_token_lengths':True,'limits':limits,'available_evidence_tokens':available,
            'selected':[p['name'] for p in chosen],'selected_tokens':sum(p['tokens'] for p in chosen),
            'remaining_tokens':available-sum(p['tokens'] for p in chosen)}

def trajectory_inputs():
    cases={
        'raw':([2000,4000,6000,8000,10000],[]),
        'compact_and_resume':([2000,4000,3000,4000,5000],[6000]),
        'compact_but_repeat':([2000,4000]+[4000]*8,[6000]),
    }
    return {k:{'agent_input_lengths':a,'compressor_input_lengths':c,
               'agent_calls':len(a),'compressor_calls':len(c),'agent_peak_tokens':max(a),
               'all_input_tokens':sum(a)+sum(c)}
            for k,(a,c) in cases.items()}

def directed_counts(n):
    return {'nodes':n,'chain_edges':n-1,'dense_dag_edges':n*(n-1)//2,
            'one_call_per_node_and_edge_chain':2*n-1,
            'one_call_per_node_and_edge_dense':n+n*(n-1)//2}

def conversation_depth():
    # Depth convention: a comment directly under the post has depth 0.
    comments=[
        {'id':'a','parent':'post','author':'A'},
        {'id':'b','parent':'post','author':'B'},
        {'id':'c','parent':'a','author':'C'},
        {'id':'d','parent':'c','author':'A'},
        {'id':'e','parent':'post','author':'C'},
    ]
    depths={}
    for c in comments:
        depths[c['id']]=0 if c['parent']=='post' else depths[c['parent']]+1
    return {'depth_by_comment':depths,'root_comment_share':sum(x==0 for x in depths.values())/len(depths),
            'max_depth':max(depths.values())}

def intervals(times):
    gaps=[b-a for a,b in zip(times,times[1:])]
    return {'times':times,'gaps':gaps,'mean_gap':mean(gaps),'population_std':pstdev(gaps),
            'coefficient_of_variation':pstdev(gaps)/mean(gaps)}

def classification_slices():
    counts={
        'baseline':{'short':(14,20),'long':(72,80)},
        'candidate':{'short':(16,20),'long':(70,80)},
    }
    return {name:{
        'groups':{group:{'correct':c,'samples':n,'accuracy':c/n} for group,(c,n) in groups.items()},
        'overall_accuracy':sum(c for c,n in groups.values())/sum(n for c,n in groups.values()),
        'samples':sum(n for c,n in groups.values()),
    } for name,groups in counts.items()}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result={
        'scope':'Constructed arithmetic and structured-record examples; no model inference or external posting.',
        'budget':context_budget(),
        'trajectory':trajectory_inputs(),
        'topology_counts':directed_counts(8),
        'parallel_minutes':{'subtasks':[8,10,12],'handoff':2,'integration':6,'elapsed':max([8,10,12])+2+6,'sequential_task_work':sum([8,10,12])},
        'posting_intervals':{'periodic':intervals([0,30,60,90,120]),'bursty':intervals([0,1,2,120,121])},
        'conversation_depth':conversation_depth(),
        'conference_acceptance':{'scope':'lecture website screenshot','accepted':48,'submitted':247,'rate':48/247},
        'conference_report_acceptance':{'scope':'organizer report complete submissions','accepted':48,'submitted':253,'rate':48/253},
        'classification_slices':classification_slices(),
    }
    assert result['budget']['available_evidence_tokens']==9500
    assert result['budget']['selected_tokens']==6600
    assert result['budget']['remaining_tokens']==2900
    assert result['trajectory']['raw']['all_input_tokens']==30000
    assert result['trajectory']['compact_and_resume']['all_input_tokens']==24000
    assert result['trajectory']['compact_but_repeat']['all_input_tokens']==44000
    assert result['topology_counts']['dense_dag_edges']==28
    assert result['parallel_minutes']['elapsed']==20
    assert result['classification_slices']['baseline']['overall_accuracy']==0.86
    assert result['classification_slices']['candidate']['overall_accuracy']==0.86
    (OUT/'checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
