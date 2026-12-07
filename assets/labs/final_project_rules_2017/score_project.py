"""2017 Fall final-project score examples. All supplied cases meet their deadlines."""
import argparse,json
from pathlib import Path
RANK_POINTS={"30":1.5,"50":1.0,"70":0.5,"outside":0.0}
def score_project(case):
    topic=case["reported_topic"]
    p=case["topics"][topic]
    early_simple=bool(p["simple_before_stage2"])
    early_strong=bool(p["strong_before_stage3"])
    rows=[
        ("報告",sum(case["report"].values())),
        ("組隊",3 if p["team_complete_before_stage1"] else 0),
        ("Stage Two 前過 simple",2 if early_simple else 0),
        ("Stage Three 前過 strong",2 if early_strong else 0),
        ("最終期限前過 simple",2 if early_simple or p["simple_by_final"] else 0),
        ("最終期限前過 strong",2 if early_strong or p["strong_by_final"] else 0),
        ("public 排名",RANK_POINTS[str(p["public_tier"])]),
        ("private 排名",RANK_POINTS[str(p["private_tier"])]),
        ("GitHub",case["github_points"]),
        ("互評",case["peer_points"]),
    ]
    regular=sum(x[1] for x in rows)
    presentation=2 if case["presentation_completed"] else 0
    voting={1:3,2:2,3:1}.get(case["presentation_voting_place"],0) if case["presentation_completed"] else 0
    return {"name":case["name"],"reported_topic":topic,"components":[{"component":k,"points":v} for k,v in rows],
            "regular_points":regular,"presentation_points":presentation,"voting_points":voting,
            "total_points":regular+presentation+voting}
def run(cases):return [score_project(x) for x in cases]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",required=True,type=Path);p.add_argument("--output",type=Path);args=p.parse_args()
    result=run(json.loads(args.input.read_text(encoding="utf-8")));text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(text+"\n",encoding="utf-8")
    print(text)
