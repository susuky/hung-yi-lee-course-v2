"""Inspect the historical Spring HW6 trainer, collator and checkpoint schedule."""
from pathlib import Path
import json, math, re, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from spring_hw6_forgetting2025_data import OUT, MODEL, OFFICIAL, read_rows, format_rows, save
import torch, transformers, trl, peft, accelerate
from datasets import Dataset
from transformers import (Trainer, TrainingArguments, LlamaConfig, LlamaForCausalLM,
                          DataCollatorForLanguageModeling)
from transformers.trainer_callback import DefaultFlowCallback, TrainerState, TrainerControl
from trl import SFTConfig, SFTTrainer
torch.set_num_threads(1)

class CountingModel(torch.nn.Module):
    def __init__(self, count):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.25))
        self.count = count
        self.seen = []
    def forward(self, input_ids, labels):
        self.seen.extend(input_ids.detach().view(-1).tolist())
        logits = self.weight * input_ids.float() / self.count
        return {"loss": (logits - labels).square().mean(), "logits": logits}

def trace_trainer(count, epochs, outdir):
    model = CountingModel(count)
    dataset = Dataset.from_list([{"input_ids": [i], "labels": [float(i)/count]}
                                 for i in range(count)])
    args = TrainingArguments(output_dir=str(outdir / f"counter-{count}-{epochs}"),
        use_cpu=True, per_device_train_batch_size=1, gradient_accumulation_steps=4,
        num_train_epochs=epochs, group_by_length=True, seed=1126, data_seed=1126,
        learning_rate=2e-4, optim="adamw_torch", lr_scheduler_type="linear",
        report_to="none", disable_tqdm=True, logging_strategy="no", save_strategy="no",
        dataloader_pin_memory=False)
    trainer = Trainer(model=model, args=args, train_dataset=dataset)
    result = trainer.train()
    counts = {i: model.seen.count(i) for i in range(count)} if count <= 20 else None
    return {"dataset_rows": count, "requested_epochs": epochs,
            "planned_max_steps": trainer.state.max_steps, "actual_updates": result.global_step,
            "forward_rows": len(model.seen), "finished_epoch": trainer.state.epoch,
            "first16": model.seen[:16], "last16": model.seen[-16:],
            "missing_indices": sorted(set(range(count))-set(model.seen)),
            "seen_counts": counts,
            "whole_forward_sequence": model.seen if count <= 20 else None}

def inspect_sft(outdir):
    all_rows = read_rows("gsm8k_train.jsonl")
    tokenizer, records, texts, _ = format_rows(all_rows, shots=1, seed=42)
    longest = max(range(len(records)), key=lambda i: records[i]["tokens"])
    chosen = [0, 1, longest]
    config = LlamaConfig(vocab_size=128256, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         bos_token_id=128000, eos_token_id=128009, tie_word_embeddings=True)
    model = LlamaForCausalLM(config)
    args = SFTConfig(output_dir=str(outdir / "sft-preprocessing"), use_cpu=True,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        max_seq_length=records[longest]["tokens"], dataset_text_field="text",
        report_to="none", bf16=False, fp16=False, dataset_num_proc=1, disable_tqdm=True)
    trainer = SFTTrainer(model=model, args=args,
        train_dataset=Dataset.from_list([{"text": texts[i]} for i in chosen]),
        processing_class=tokenizer)
    features = [{"input_ids": r["input_ids"], "attention_mask": r["attention_mask"]}
                for r in trainer.train_dataset]
    batch = trainer.data_collator(features[:2])
    result = {"chosen_indices": chosen, "measured_lengths": [records[i]["tokens"] for i in chosen],
              "trainer_lengths": [len(r["input_ids"]) for r in trainer.train_dataset],
              "max_seq_length": args.max_seq_length,
              "tokenizer_length_after_add": len(tokenizer), "added_pad_id": tokenizer.pad_token_id,
              "embedding_rows": model.get_input_embeddings().num_embeddings,
              "batch_shape": list(batch["input_ids"].shape),
              "pad_positions": int((batch["attention_mask"] == 0).sum()),
              "masked_labels": int((batch["labels"] == -100).sum()),
              "eot_in_input": int((batch["input_ids"] == 128009).sum()),
              "eot_in_labels": int((batch["labels"] == 128009).sum()),
              "first12_input_ids": batch["input_ids"][0, :12].tolist(),
              "first12_labels": batch["labels"][0, :12].tolist()}
    single = trainer.data_collator(features[:1])
    result["batch1_pad_positions"] = int((single["attention_mask"] == 0).sum())
    try:
        model.get_input_embeddings()(batch["input_ids"])
        result["added_pad_embedding_lookup"] = "succeeded"
    except IndexError as error:
        result["added_pad_embedding_lookup"] = type(error).__name__ + ": " + str(error)
    tokenizer.pad_token = "<|finetune_right_pad_id|>"
    repaired = DataCollatorForLanguageModeling(tokenizer, mlm=False)(features[:2])
    embedded = model.get_input_embeddings()(repaired["input_ids"])
    result["existing_pad_id"] = tokenizer.pad_token_id
    result["existing_pad_embedding_shape"] = list(embedded.shape)
    result["existing_pad_masked_labels"] = int((repaired["labels"] == -100).sum())
    return result

def checkpoint_steps(max_steps=1868):
    args = TrainingArguments(output_dir=str(OUT / "schedule-only"), use_cpu=True,
                             save_strategy="steps", save_steps=.1,
                             logging_strategy="steps", logging_steps=.1, report_to="none")
    interval = math.ceil(max_steps * .1)
    state = TrainerState(max_steps=max_steps, save_steps=interval, logging_steps=interval)
    callback = DefaultFlowCallback()
    saves, logs = [], []
    for step in range(1, max_steps+1):
        state.global_step = step
        control = callback.on_step_end(args, state, TrainerControl())
        if control.should_save:
            saves.append(step)
        if control.should_log:
            logs.append(step)
    return {"max_steps": max_steps, "fraction": .1, "interval": interval,
            "save_steps": saves, "logging_steps": logs}

def saved_training_output():
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    outputs = notebook["cells"][18]["outputs"]
    html = "\n".join("".join(o.get("data", {}).get("text/html", [])) for o in outputs)
    plain = "\n".join("".join(o.get("data", {}).get("text/plain", [])) for o in outputs)
    curve = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S):
        cells = [re.sub("<[^>]*>", "", c).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
        if len(cells) == 2 and cells[0].isdigit():
            curve.append({"step": int(cells[0]), "loss": float(cells[1])})
    def number(pattern):
        found = re.search(pattern, plain)
        return float(found.group(1)) if found else None
    return {"source": str(OFFICIAL.relative_to(ROOT)) + " cell18 saved output",
            "curve": curve, "global_step": number(r"global_step=(\d+)"),
            "final_training_loss": number(r"training_loss=([\d.]+)"),
            "training_seconds": number(r"'train_runtime': ([\d.]+)"),
            "label": "Historical TA output; these values are not generated by the CPU counter."}

def run_mechanics(output=OUT, include_full_count=True, small_count=9, epochs=(1,2,3)):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {"versions": {m.__name__: m.__version__ for m in [torch, transformers, trl, peft, accelerate]},
              "sft": inspect_sft(output),
              "trainer_counter": [trace_trainer(small_count, n, output) for n in epochs],
              "checkpoints": checkpoint_steps(), "official_saved_training": saved_training_output()}
    if include_full_count:
        result["trainer_counter"].append(trace_trainer(7473, 1, output))
    save(output / "mechanics-results.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result

if __name__ == "__main__":
    run_mechanics()
