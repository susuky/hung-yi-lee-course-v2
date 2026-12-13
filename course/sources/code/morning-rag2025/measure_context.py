"""Measure the actual chat-template tokens; loads the Gemma tokenizer only."""
from pathlib import Path
import json
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output"
SYSTEM_PROMPT="請根據提供的《紅樓夢》原文回答問題。多個子問題逐一回答；原文不足時，指出缺少的資料。回答精簡，保留人物、關係、金額與用途。"
def messages(query,chosen):
    context="\n\n".join(
        "["+c["id"]+"｜第"+"/".join(str(n) for n in c["chapters"])+"回]\n"+c["text"]
        for c in chosen)
    return [{"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":"問題："+query+"\n\n原文：\n"+context}]
def main():
    tok=AutoTokenizer.from_pretrained(ROOT/"model-gemma-tokenizer",local_files_only=True,use_fast=True)
    cases=[]
    for stride in [512,384]:
        data=json.loads((OUT/f"size512-stride{stride}-results.json").read_text(encoding="utf-8"))
        chunks=json.loads((OUT/f"size512-stride{stride}-chunks.json").read_text(encoding="utf-8"))
        byid={c["id"]:c for c in chunks}
        q=next(q for q in data["questions"] if q["public_index_zero_based"]==20)
        for k in [3,5,10,15]:
            selected=[byid[r["id"]] for r in q["methods"]["rrf"]["ranking"][:k]]
            chats=messages(q["query"],selected)
            ids=tok.apply_chat_template(chats,tokenize=True,add_generation_prompt=True)
            rendered=tok.apply_chat_template(chats,tokenize=False,add_generation_prompt=True)
            cases.append({"stride":stride,"top_k":k,"selected_ids":[c["id"] for c in selected],
                "raw_document_characters":sum(len(c["text"]) for c in selected),
                "chat_input_tokens":len(ids),"max_new_tokens":256,
                "input_plus_output_budget":len(ids)+256,
                "messages":chats,"rendered_prompt":rendered})
            print("CONTEXT",stride,k,len(ids),"tokens",flush=True)
    (OUT/"gemma-context-lengths.json").write_text(json.dumps({
        "tokenizer_model_id":"unsloth/gemma-3-4b-it",
        "download_date":"2026-11-11","transformers_version":"4.57.3",
        "operation":"tokenizer and chat template only",
        "model_config_max_position_embeddings":131072,"public_query_index_zero_based":20,
        "system_prompt":SYSTEM_PROMPT,"cases":cases},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
