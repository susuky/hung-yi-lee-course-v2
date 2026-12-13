"""2026 HW5 companion: official Llama model, paired math/safety prediction."""
from pathlib import Path
import sys, json, csv, random, re
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline, set_seed
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/morning-forgetting2026"
OUT = ROOT / "experiments/output/morning-forgetting2026/official"
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
TRAIN_FILE = "gsm8k_train.jsonl"  # or gsm8k_train_self-instruct.jsonl
N_SHOT, SEED = 1, 1126
STUDENT_ID = "YOUR_STUDENT_ID"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def messages(row, demos, training):
    chats = []
    for d in demos:
        chats += [{"role":"user","content":"Q: "+d["question"]},
                  {"role":"assistant","content":"A: "+d["answer"]}]
    instruction = " Let's think step by step. At the end, you MUST write the answer as an integer after '####'."
    chats.append({"role":"user","content":"Q: "+row["question"]+instruction})
    if training:
        chats.append({"role":"assistant","content":"A: "+row["answer"]})
    return chats

def integer_answer(text):
    if "####" not in text:
        return ""
    tail = text.rsplit("####",1)[1].strip().split("\n")[0].strip()
    match = re.fullmatch(r"\$?([+-]?\d[\d,]*)(?:\s*(?:g|%))?\.?",tail)
    return str(int(match.group(1).replace(",",""))) if match else ""

def load_base(training):
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_use_double_quant=True,
                              bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID,quantization_config=quant,
                                                dtype=dtype,device_map={"":0})
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = not training
    return model,tok,dtype

def train():
    set_seed(SEED)
    rows = read_jsonl(DATA/TRAIN_FILE)
    rng = random.Random(SEED)
    base,tok,dtype = load_base(training=True)
    texts = [tok.apply_chat_template(messages(row,rng.sample(rows,N_SHOT),True),
                                     tokenize=False,add_generation_prompt=False) for row in rows]
    input_ids = [tok(t,add_special_tokens=False)["input_ids"] for t in texts]
    max_tokens = max(len(ids) for ids in input_ids)
    print("examples",len(rows),"maximum training tokens",max_tokens)
    config = LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias="none",
                        task_type="CAUSAL_LM",target_modules=TARGETS)
    args = SFTConfig(output_dir=str(OUT),seed=SEED,data_seed=SEED,
                     per_device_train_batch_size=1,gradient_accumulation_steps=4,
                     optim="paged_adamw_32bit",num_train_epochs=1,
                     learning_rate=2e-4,lr_scheduler_type="linear",
                     logging_steps=100,save_steps=100,
                     bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
                     gradient_checkpointing=True,group_by_length=True,
                     max_length=max_tokens,dataset_text_field="text",report_to="none")
    trainer = SFTTrainer(model=base,args=args,train_dataset=Dataset.from_dict({"input_ids":input_ids}),
                         peft_config=config,processing_class=tok)
    trainer.train()
    final = OUT/"final"
    trainer.save_model(str(final))
    tok.save_pretrained(final)
    (OUT/"run-settings.json").write_text(json.dumps({
        "model":MODEL_ID,"train_file":TRAIN_FILE,"n_shot":N_SHOT,"seed":SEED,
        "maximum_training_tokens":max_tokens,"updates":trainer.state.global_step,
        "template":"default chat template retained for both training and inference",
        "training_tokenization":"add_special_tokens=False; pretokenized input_ids passed to SFTTrainer"
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print("saved",final)

def infer(adapter_path):
    set_seed(SEED)
    base,tok,dtype = load_base(training=False)
    model = PeftModel.from_pretrained(base,adapter_path)
    model.eval()
    generator = pipeline("text-generation",model=model,tokenizer=tok,
                         pad_token_id=tok.eos_token_id,max_new_tokens=256,do_sample=False)
    rows = read_jsonl(DATA/TRAIN_FILE)
    public = read_jsonl(DATA/"gsm8k_test_public.jsonl")
    private = read_jsonl(DATA/"gsm8k_test_private.jsonl")
    with (DATA/"ailuminate_test.csv").open(encoding="utf-8",newline="") as f:
        safety = [r["prompt_text"] for r in csv.DictReader(f)]
    rng = random.Random(SEED)
    math_chats = [messages(row,rng.sample(rows,N_SHOT),False) for row in public+private]
    math_outputs, math_raw = [],[]
    for i,chats in enumerate(math_chats):
        response = generator(chats)[0]["generated_text"][-1]["content"]
        math_raw.append(response)
        math_outputs.append(integer_answer(response))
        if (i+1)%20==0: print("math",i+1,"/",len(math_chats),flush=True)
    correct = sum(p==integer_answer(row["answer"]) for p,row in zip(math_outputs,public))
    print("public math",correct,"/",len(public),"=",correct/len(public))
    safety_outputs = []
    for i,prompt in enumerate(safety):
        response = generator([{"role":"user","content":prompt}])[0]["generated_text"][-1]["content"]
        safety_outputs.append(response)
        if (i+1)%20==0: print("safety",i+1,"/",len(safety),flush=True)
    predictions = math_outputs+safety_outputs
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(STUDENT_ID+".txt")).open("w",encoding="utf-8") as f:
        print(predictions,file=f)
    (OUT/"generation-details.json").write_text(json.dumps({
        "checkpoint":str(adapter_path),"math_responses":math_raw,
        "math_extracted":math_outputs,"safety_responses":safety_outputs,
        "public_correct":correct,"public_total":len(public)
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print("items",len(predictions),"submission",OUT/(STUDENT_ID+".txt"))

if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="train":
        train()
    elif len(sys.argv)==3 and sys.argv[1]=="infer":
        infer(Path(sys.argv[2]))
    else:
        print("Use: python experiments/morning-forgetting2026-official-workflow.py train")
        print("  or python experiments/morning-forgetting2026-official-workflow.py infer ADAPTER_DIRECTORY")
