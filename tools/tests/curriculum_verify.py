"""Curriculum invariants and offline challenge baselines. Run: python tools/tests/curriculum_verify.py."""
from pathlib import Path
import tempfile
import collections, importlib.util, json, math, re, sys
ROOT=(Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0,str(ROOT.parent / 'tools'))
from build_study_units import build_study_units, learning_objectives, normalize_level, section_nodes, _split_markup, plain_text

def check(condition,message):
    if not condition:raise AssertionError(message)

def verify_lessons():
    lessons=[json.loads(p.read_text(encoding="utf8")) for p in sorted((ROOT/"content/lessons").glob("*.json"))]
    by_id={lesson["id"]:lesson for lesson in lessons}
    check(len(by_id)==len(lessons),"duplicate lesson ids")
    visiting=set();visited=set()
    def visit(sid):
        check(sid not in visiting,"prerequisite cycle: "+sid)
        if sid in visited:return
        check(sid in by_id,"missing prerequisite "+sid)
        visiting.add(sid)
        for prerequisite in by_id[sid].get("prerequisites",[]):visit(prerequisite)
        visiting.remove(sid);visited.add(sid)
    for sid in by_id:visit(sid)
    fixture='<details id="fixture"><summary>Worked example</summary><div><table><thead><tr><th>Index</th></tr></thead><tbody>'+''.join('<tr><td>Row '+str(i)+'</td></tr>' for i in range(100))+'</tbody></table></div></details>'
    split=_split_markup(fixture,500)
    check(len(split)>1,"nested wrapper fixture splits")
    check(re.sub(r"\s+","","".join(x["text"] for x in split))==re.sub(r"\s+","",plain_text(fixture)),"nested wrapper text preserved")
    stats=collections.Counter();long=[]
    for lesson in lessons:
        lid=lesson["id"];units=build_study_units(lesson)
        check(lesson["level"] in {"入門","中階","進階"},lid+" level")
        check(normalize_level(lesson)==lesson["level"],lid+" level normalization")
        check(units and len({u["id"] for u in units})==len(units),lid+" unit ids")
        check(all(u["minutes"]>0 and u["title"] for u in units),lid+" unit labels")
        if lesson.get("minutes"):check(sum(u["minutes"] for u in units)==lesson["minutes"],lid+" duration changed")
        questions=[i for u in units for i in u["exerciseIndices"]]
        check(sorted(questions)==list(range(len(lesson.get("exercises",[])))),lid+" question mapping")
        source={s["id"]:s for s in lesson["sections"]};coverage=collections.defaultdict(list);order=[];part_totals={}
        for unit in units:
            ranges={r["sectionId"]:r for r in unit.get("sectionRanges",[])}
            for part in unit.get("sectionParts",[]):
                ranges[part["sectionId"]]=part
                check(part_totals.get(part["sectionId"],part["total"])==part["total"],lid+" fragment totals")
                part_totals[part["sectionId"]]=part["total"]
            for sid in unit["sectionIds"]:
                check(sid in source,lid+" missing section "+sid)
                if not order or order[-1]!=sid:order.append(sid)
                r=ranges.get(sid)
                coverage[sid].append((r["start"],r["end"]) if r else None)
            for qi in unit["exerciseIndices"]:
                q=lesson["exercises"][qi];reference=q.get("section_id") or q.get("section")
                if reference in source:check(reference in unit["sectionIds"],lid+" explicit question reference")
            if unit["minutes"]>30:long.append({"lesson":lid,"unit":unit["id"],"minutes":unit["minutes"],
                "ranges":unit.get("sectionRanges",[]),"sections":unit["sectionIds"]})
        check(order==[s["id"] for s in lesson["sections"]],lid+" section order")
        for sid,intervals in coverage.items():
            if None in intervals:check(intervals==[None],lid+" duplicated whole section "+sid)
            else:
                position=0
                for start,end in intervals:
                    check(start==position and end>start,lid+" slice gap/overlap "+sid);position=end
                check(position==(part_totals[sid] if sid in part_totals else len(section_nodes(source[sid]))),lid+" slice does not reach end "+sid)
        fragmented={f["sectionId"] for u in units for f in u.get("sectionFragments",[])}
        for sid in fragmented:
            fragments=[f["html"] for u in units for f in u.get("sectionFragments",[]) if f["sectionId"]==sid]
            def data_rows(markup):return len(re.findall(r"<tr\b",re.sub(r"<thead\b[\s\S]*?</thead>","",markup,flags=re.I),re.I))
            check(sum(data_rows(x) for x in fragments)==data_rows(source[sid]["html"]),lid+" table data rows preserved "+sid)
            for markup in fragments:
                domids=re.findall(r"\bid=[\"']([^\"']+)",markup)
                check(len(domids)==len(set(domids)),lid+" duplicate fragment DOM ids "+sid)
        explicit=lesson.get("learning_objectives")
        if explicit:check(learning_objectives(lesson)==explicit,lid+" explicit objectives changed")
        stats["lessons"]+=1;stats["units"]+=len(units);stats["minutes"]+=sum(u["minutes"] for u in units)
        stats["15to30"]+=sum(15<=u["minutes"]<=30 for u in units)
        stats["under15"]+=sum(u["minutes"]<15 for u in units)
        stats["over30"]+=sum(u["minutes"]>30 for u in units)
        stats["sliced_units"]+=sum(bool(u.get("sectionRanges") or u.get("sectionFragments")) for u in units)
        if stats["lessons"]%100==0:print("verified",stats["lessons"],flush=True)
    return by_id,dict(stats),long

def verify_challenges(by_id):
    script=(ROOT/"data/skill-challenges.js").read_text(encoding="utf8")
    challenges=json.loads(script.split("=",1)[1].strip().removesuffix(";"))
    expected={"foundations","linear-algebra","local-llm","train-small-model","coding-agent","generation","speech","reinforcement","circuits","research-engineering"}
    check({c["routeId"] for c in challenges}==expected,"route challenge coverage")
    check(len({c["id"] for c in challenges})==10,"challenge ids")
    results={}
    for challenge in challenges:
        route=challenge["routeId"]
        check(sum(r["points"] for r in challenge["rubric"])==100,route+" rubric")
        check(all(sid in by_id for sid in challenge["lessonIds"]),route+" prerequisite lesson")
        for link in challenge["links"]:check((ROOT/link["href"]).is_file(),route+" link "+link["href"])
        spec=importlib.util.spec_from_file_location(route,ROOT/"downloads/skill-labs"/(route+".py"))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        results[route]=module.run()
    x=results["foundations"];check(x["gradient_max_error"]<1e-5,"regression gradient")
    check(min(r.get("test_mse",math.inf) for r in x["runs"])<0.02,"regression convergence")
    for row in results["linear-algebra"]["runs"]:
        check(abs(row["sum"]-1)<1e-10 and row["l1_residual"]<1e-8,"PageRank fixed point")
    cases=results["local-llm"]["cases"]
    check(next(c for c in cases if c["kv_heads"]==8 and c["batch"]==1 and c["context"]==4096)["kv_gib"]==0.5,"KV cache bytes")
    check(max(r["validation"]["accuracy"] for r in results["train-small-model"]["runs"])>=0.85,"logistic baseline")
    check(0<results["coding-agent"]["passed"]<results["coding-agent"]["total"],"repair exercise must expose defects")
    for row in results["generation"]["runs"]:
        check(row["known_noise_mse"]<1e-20,"known-noise reconstruction")
        check(abs(row["estimated_noise_mse"]/row["predicted_mse"]-1)<0.15,"noise-error Monte Carlo")
    x=results["speech"];check(x["best_sequence"]=="a" and x["greedy"]=="","CTC counterexample")
    check(x["repeat_checks"]["a_a"]=="aa" and x["repeat_checks"]["aaa"]=="a","CTC repeats")
    check(results["reinforcement"]["bellman_residual"]<1e-8,"Bellman solution")
    for row in results["circuits"]["runs"]:
        check(row["kcl_max_amp"]<1e-10 and abs(row["power_balance_watt"])<1e-10 and abs(row["thevenin_voltage_error"])<1e-10,"circuit consistency")
    check(results["research-engineering"]["paired_shift_accuracy_gain"]>0.4,"shortcut shift signal")
    return results

if __name__=="__main__":
    by_id,stats,long=verify_lessons()
    results=verify_challenges(by_id)
    output=Path(tempfile.mkdtemp(prefix="hylee-curriculum-test-"))
    (output/"curriculum-stats.json").write_text(json.dumps({"stats":stats,"long_units":long},ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (output/"skill-lab-baselines.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    check(not long,"remaining units longer than 30 minutes")
    print(json.dumps({"status":"passed","stats":stats,"long_units":long,"labs":len(results)},ensure_ascii=False),flush=True)
