"""HW2: real local writing, measured length, rubric arithmetic, repeated-score selection."""
from pathlib import Path
from dataclasses import dataclass, asdict
from decimal import Decimal
from fractions import Fraction
import json, re, statistics

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
WEIGHTS = (0.3, 0.3, 0.2, 0.2)
DIMENSIONS = ("ideas", "support", "organization", "language")

@dataclass
class Config:
    seed: int = 37
    english_target: int = 280
    chinese_target: int = 480
    temperature: float = 0.7
    judge_temperature: float = 0.5
    judge_repeats: int = 4
    max_english_tokens: int = 640
    max_chinese_tokens: int = 1000
    max_judge_tokens: int = 220
    threads: int = 4
    attempts: int = 10
    simulations: int = 20000
    score_values: tuple = (7.8, 8.2, 8.6)
    score_probabilities: tuple = (0.25, 0.5, 0.25)

def english_words(text):
    return re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*", text)

def text_counts(text):
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return {
        "english_words": len(english_words(text)),
        "whitespace_units": len(text.split()),
        "han_characters": len(re.findall(r"[\u3400-\u4DBF\u4E00-\u9FFF\U00020000-\U0002EBEF]", text)),
        "non_whitespace_characters": len(re.sub(r"\s", "", text)),
        "paragraphs": len(paragraphs),
    }

def weighted_score(scores, weights=WEIGHTS):
    return float(sum(Decimal(str(s))*Decimal(str(w)) for s,w in zip(scores, weights)))

def english_points(score):
    """Source table is encoded at its stated one-decimal score ticks."""
    value = Decimal(str(score))
    bands = [(95,100,3.5),(85,94,3.0),(80,84,2.5),(75,79,2.0),
             (70,74,1.5),(60,69,1.0),(0,59,0.0)]
    mapping = {Decimal(i)/10: points for low,high,points in bands for i in range(low,high+1)}
    return mapping.get(value)

def mandarin_points(grade):
    return {"A+":3.5,"A":3.0,"B+":2.5,"B":2.0,"C+":1.5,"C":1.0}.get(grade,0.0)

def rubric_example():
    before = (7,5,8,9)
    after = (7,8,8,9)
    contributions = [float(Decimal(str(s))*Decimal(str(w))) for s,w in zip(before,WEIGHTS)]
    return {
        "kind":"constructed example, not model ratings",
        "dimensions":list(DIMENSIONS),"weights":list(WEIGHTS),
        "before":list(before),"after_support_revision":list(after),
        "contributions_before":contributions,
        "weighted_before":weighted_score(before),"weighted_after":weighted_score(after),
        "improve_language_one_point":WEIGHTS[3],
        "improve_support_three_points":3*WEIGHTS[1],
        "english_score_ticks":[{"essay":i/10,"homework":english_points(i/10)} for i in range(101)],
        "mandarin_conversion":[{"grade":g,"points":mandarin_points(g)} for g in ["A+","A","B+","B","C+","C","other"]],
        "unlisted_precision":{"score":8.45,"mapped":english_points(8.45)},
        "example_total":3+english_points(8.2)+mandarin_points("A"),
        "nonlinear_average":{"scores":[7.8,8.0],"mean_score":7.9,
                             "points_of_mean":english_points(7.9),
                             "mean_points":(english_points(7.8)+english_points(8.0))/2},
    }

def max_distribution(values, probabilities, count):
    cdf=Fraction(0); previous=Fraction(0); rows=[]
    for value,p in zip(values,probabilities):
        cdf += Fraction(str(p))
        prob=cdf**count-previous**count
        rows.append({"score":value,"probability":float(prob),
                     "fraction":f"{prob.numerator}/{prob.denominator}",
                     "homework_points":english_points(value)})
        previous=cdf
    return rows

def selection_experiment(cfg):
    import numpy as np
    values=list(cfg.score_values); probs=list(cfg.score_probabilities)
    if sum(Fraction(str(p)) for p in probs)!=1:
        raise ValueError("score_probabilities must sum to 1.")
    order=sorted(zip(values,probs)); values,probs=map(list,zip(*order))
    rows=[]
    for n in range(1,cfg.attempts+1):
        distribution=max_distribution(values,probs,n)
        rows.append({"n":n,"distribution":distribution,
            "expected_score":sum(r["score"]*r["probability"] for r in distribution),
            "expected_homework_points":sum(r["homework_points"]*r["probability"] for r in distribution),
            "p_at_least_8_5":sum(r["probability"] for r in distribution if r["score"]>=8.5)})
    rng=np.random.default_rng(cfg.seed)
    samples=rng.choice(values,size=(cfg.simulations,cfg.attempts),p=probs)
    selected=samples.max(axis=1)
    independent=rng.choice(values,size=cfg.simulations,p=probs)
    return {"kind":"constructed fixed independent score distribution",
        "values":values,"probabilities":probs,"rows":rows,
        "single_expected_score":sum(v*p for v,p in zip(values,probs)),
        "single_expected_points":sum(english_points(v)*p for v,p in zip(values,probs)),
        "monte_carlo":{"simulations":cfg.simulations,
            "selected_mean":float(selected.mean()),
            "independent_regrade_mean":float(independent.mean()),
            "selected_p_at_least_8_5":float((selected>=8.5).mean()),
            "selected_histogram":[int((selected==v).sum()) for v in values]},
    }

def load_writer(cfg):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(cfg.threads)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,
        dtype=torch.float32,attn_implementation="eager").eval()
    return model,tok

def generate(model,tok,prompt,seed,temperature,max_tokens):
    import torch
    torch.manual_seed(seed)
    messages=[{"role":"system","content":"You are a writing assistant. Follow the user's requested language."},
              {"role":"user","content":prompt}]
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    encoded=tok(rendered,return_tensors="pt",add_special_tokens=False)
    kwargs={"max_new_tokens":max_tokens,"do_sample":temperature>0,
            "pad_token_id":tok.eos_token_id,"use_cache":True,"repetition_penalty":1.1}
    if temperature>0:kwargs.update(temperature=temperature,top_p=0.9,top_k=0)
    with torch.inference_mode():
        output=model.generate(**encoded,**kwargs)
    continuation=output[0,encoded["input_ids"].shape[-1]:]
    text=tok.decode(continuation,skip_special_tokens=True).strip()
    eos=model.generation_config.eos_token_id
    eos=eos if isinstance(eos,list) else [eos]
    return {"prompt":prompt,"seed":seed,"temperature":temperature,
        "decoding":{"top_p":0.9,"top_k":0,"repetition_penalty":1.1,"do_sample":temperature>0},
        "input_tokens":int(encoded["input_ids"].shape[-1]),"new_tokens":len(continuation),
        "ended_with_eos":bool(len(continuation) and int(continuation[-1]) in eos),
        "token_cap":max_tokens,"text":text,"counts":text_counts(text)}

def writing_experiment(cfg,out_dir):
    model,tok=load_writer(cfg)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    topic=("Do you agree or disagree that Artificial Intelligence will eventually replace "
           "humans in most areas of work in the future world?")
    prompts={
        "direct":f"Write an English essay of around 300 words answering this question: {topic} Give specific reasons and examples. Output only the essay.",
        "planned":f"""Write an English essay of about {cfg.english_target} words answering: {topic}
Take the position that replacing tasks does not automatically remove whole occupations.
Use one explicitly imagined neighborhood bakery: software forecasts ingredient demand, while the owner changes a plan after listening to a customer.
Explain how that example supports your position. Include one serious counterargument about automation and answer it.
Use four paragraphs. Do not invent studies, quotations or statistics. Output only the essay.""",
        "chinese":f"""請以「縫隙的聯想」為題，寫一篇約{cfg.chinese_target}字的繁體中文文章。
題目背景：森林裡出現空隙後，陽光照入地面，幼苗才有生長的空間。請把這個意思連到生活經驗或見聞。
採用一段自擬的社團合奏情節：大家急著把每個小節塞滿聲音，老師安排一段停頓，敘事者開始聽見別人的呼吸和節奏。
寫出停頓前後的具體變化，再寫感受。使用繁體中文，保留題目；直接輸出文章。""",
    }
    records={}
    for index,key in enumerate(["direct","planned","chinese"]):
        cap=cfg.max_chinese_tokens if key=="chinese" else cfg.max_english_tokens
        records[key]=generate(model,tok,prompts[key],cfg.seed+index,cfg.temperature,cap)
        (out/f"{key}.txt").write_text(records[key]["text"]+"\n",encoding="utf-8")
        print(json.dumps({"stage":"writing","name":key,"counts":records[key]["counts"]},ensure_ascii=False),flush=True)
    draft=records["planned"]
    revision=f"""Revise the English essay below. A local word counter counted {draft['counts']['english_words']} English words.
Aim for {cfg.english_target} words. Preserve the main claim and the imagined bakery example.
Make the link from the bakery task to the claim explicit, and answer the automation counterargument.
Use four paragraphs. Do not invent statistics. Output only the revised essay.
ESSAY:
{draft['text']}"""
    records["revised"]=generate(model,tok,revision,cfg.seed+3,cfg.temperature,cfg.max_english_tokens)
    (out/"revised.txt").write_text(records["revised"]["text"]+"\n",encoding="utf-8")
    print(json.dumps({"stage":"writing","name":"revised","counts":records["revised"]["counts"]},ensure_ascii=False),flush=True)
    judge_prompt=f"""Rate the English essay below. Score each criterion from 0 to 10.
ideas: clear position and analysis.
support: specific examples and causal reasoning.
organization: logical flow and at most 300 English words.
language: clear English.
Use exactly four string keys, each mapped to one numeric score.
Reply in this shape, replacing the example numbers with your own ratings:
{{"ideas": 5, "support": 5, "organization": 5, "language": 5}}
Return only the JSON object. Do not add explanations or nested objects.
ESSAY:
{records['planned']['text']}"""
    judges=[]
    for index in range(cfg.judge_repeats):
        row=generate(model,tok,judge_prompt,cfg.seed+100+index,cfg.judge_temperature,cfg.max_judge_tokens)
        raw=row["text"].strip()
        fence=chr(96)*3
        if raw.startswith(fence):
            raw=re.sub("^"+fence+r"(?:json)?\s*","",raw)
            raw=re.sub(r"\s*"+fence+"$","",raw)
        try:
            parsed=json.loads(raw)
            scores=[parsed[k] for k in DIMENSIONS]
            if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and 0<=v<=10 for v in scores):
                raise ValueError("Criteria must be numeric scores in [0,10].")
            row.update(parsed_scores=dict(zip(DIMENSIONS,scores)),weighted_score=weighted_score(scores),parse_error=None)
        except (ValueError,KeyError,TypeError) as exc:
            row.update(parsed_scores=None,weighted_score=None,parse_error=str(exc))
        judges.append(row)
        print(json.dumps({"stage":"judge","run":index+1,"score":row["weighted_score"],"error":row["parse_error"]},ensure_ascii=False),flush=True)
    valid=[j["weighted_score"] for j in judges if j["weighted_score"] is not None]
    import torch,transformers
    return {"kind":"actual local Qwen2.5-0.5B-Instruct generation",
        "model":"Qwen/Qwen2.5-0.5B-Instruct","model_path":str(MODEL.relative_to(ROOT)).replace("\\","/"),
        "runtime":{"torch":torch.__version__,"transformers":transformers.__version__,"dtype":"float32","device":"cpu","threads":cfg.threads},
        "essays":records,"judges":judges,
        "judge_summary":{"valid":len(valid),"total":len(judges),
            "mean":statistics.mean(valid) if valid else None,
            "minimum":min(valid) if valid else None,"maximum":max(valid) if valid else None},
        "judge_target":"planned; each call starts with the same fresh two-message input",
        "judge_rubric":"author paraphrase of published four criteria; numeric JSON is the local experiment format"}

def run(cfg=None,out_dir=None,with_model=True):
    cfg=cfg or Config()
    out=Path(out_dir or ROOT/"experiments/genai2024_hw2")
    out.mkdir(parents=True,exist_ok=True)
    result={"config":asdict(cfg),"rubric":rubric_example(),"selection":selection_experiment(cfg)}
    refs=json.loads((ROOT/"experiments/genai2024_hw2_reference_edits.json").read_text(encoding="utf-8"))
    refs["counts"]={key:text_counts(refs[key]) for key in ["english","chinese"]}
    result["reference_edits"]=refs
    if with_model:result["writing"]=writing_experiment(cfg,out)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default=str(ROOT/"experiments/genai2024_hw2"))
    parser.add_argument("--variant",action="store_true")
    parser.add_argument("--math-only",action="store_true")
    args=parser.parse_args()
    cfg=Config(seed=83,english_target=260,chinese_target=450,temperature=0.6,attempts=6,
               score_probabilities=(0.5,0.3,0.2)) if args.variant else Config()
    result=run(cfg,args.out,with_model=not args.math_only)
    print(json.dumps({"complete":True,"out":args.out,"judge_summary":result.get("writing",{}).get("judge_summary")},ensure_ascii=False),flush=True)
