"""Run the HW3 tensor observations with Transformers 4.47.0 and a tiny random Gemma 2."""
from pathlib import Path
import sys, json, argparse
ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / ".qa/spring-hw3-transformer2025-packages"
if PINNED.exists():
    sys.path.insert(0, str(PINNED))
import torch, numpy as np, transformers
from transformers import Gemma2Config, Gemma2ForCausalLM, HybridCache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
torch.set_num_threads(2)
FONT = Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 12})

def model_for(seed):
    torch.manual_seed(seed)
    cfg = Gemma2Config(
        vocab_size=19, hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=4, query_pre_attn_scalar=4, sliding_window=16,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, attention_dropout=0.0, use_cache=True)
    cfg._attn_implementation = "eager"
    return Gemma2ForCausalLM(cfg).eval()

def collect_cache(model, prompt, generate_count, spare):
    total = prompt.shape[1] + generate_count - 1
    cache = HybridCache(
        config=model.config, max_batch_size=1, max_cache_len=total + spare,
        device="cpu", dtype=model.dtype)
    current = prompt.clone()
    mask = torch.ones_like(prompt)
    pos = torch.arange(prompt.shape[1])
    rows = {0: [], 1: []}
    generated, processed, steps = [], [], []
    for step in range(generate_count):
        processed.extend(current[0].tolist())
        if step == generate_count - 1:
            before_final_keys = cache.key_cache[0][0,0].clone()
        with torch.no_grad():
            out = model(current, attention_mask=mask, cache_position=pos,
                        past_key_values=cache, use_cache=True,
                        output_attentions=True)
        for layer in rows:
            rows[layer].append(out.attentions[layer][0, 0].cpu())
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        steps.append({"step": step, "input_ids": current[0].tolist(),
                      "positions": pos.tolist(), "predicted_id": nxt.item(),
                      "attention_shape_layer0": list(out.attentions[0].shape)})
        generated.append(nxt.item())
        current = nxt[:, None]
        mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype)], dim=-1)
        pos = pos[-1:] + 1
        cache = out.past_key_values
    after_final_keys = cache.key_cache[0][0,0].clone()
    slots = []
    for row in after_final_keys:
        if float(row.abs().max()) == 0:
            slots.append("empty")
        else:
            errors = (before_final_keys - row).abs().amax(dim=-1)
            idx = int(errors.argmin())
            slots.append(f"previous slot {idx}" if float(errors[idx]) < 1e-7 else "current token")
    matrices = {k: torch.cat(v, dim=0)[:, :total].numpy() for k,v in rows.items()}
    ids = torch.tensor([processed])
    with torch.no_grad():
        full = model(ids, attention_mask=torch.ones_like(ids), use_cache=False,
                     output_attentions=True)
    reference = {k: full.attentions[k][0, 0].numpy() for k in rows}
    return {"generated": generated, "processed": processed, "steps": steps,
            "matrices": matrices, "reference": reference,
            "local_cache_last_step_slots": slots,
            "max_abs_difference": {str(k): float(np.max(np.abs(matrices[k]-reference[k]))) for k in rows}}

def run(seed=303, output_dir=None, asset_dir=None):
    output_dir = Path(output_dir or ROOT/"experiments/output/spring-hw3-transformer2025")
    asset_dir = Path(asset_dir or ROOT/"assets/notes/spring-hw3-transformer2025")
    output_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)
    model = model_for(seed)
    prompt = torch.tensor([[1, 3, 4]])
    before, after = {}, {}
    handles = []
    for layer, block in enumerate(model.model.layers):
        def pre_hook(module, args, layer=layer):
            before[layer] = args[0].detach().clone()
        def post_hook(module, args, output, layer=layer):
            after[layer] = output[0].detach().clone()
        handles.append(block.register_forward_pre_hook(pre_hook))
        handles.append(block.register_forward_hook(post_hook))
    with torch.no_grad():
        out = model(prompt, attention_mask=torch.ones_like(prompt),
                    use_cache=False, output_hidden_states=True)
    for h in handles:
        h.remove()
    index = []
    for i, state in enumerate(out.hidden_states):
        if i == 0:
            expected = model.get_input_embeddings()(prompt) * (16 ** .5)
            name = "embedding × 4"
        elif i < 4:
            expected = after[i-1]
            name = f"block {i-1} 後 = block {i} 前"
        else:
            expected = model.model.norm(after[3])
            name = "block 3 後，再做 final RMSNorm"
        index.append({"hidden_states_index": i, "meaning": name,
                      "shape": list(state.shape),
                      "max_abs_error_against_hook": float((state-expected).detach().abs().max()),
                      "last_token_l2": float(state[0,-1].norm())})
    final_gap = float((out.hidden_states[-1]-after[3]).abs().max())
    cache_exact = collect_cache(model, prompt, 3, spare=0)
    cache_spare = collect_cache(model, prompt, 3, spare=1)
    pool_ids = torch.tensor([[1, 3, 0, 0], [1, 5, 6, 7]])
    pool_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    with torch.no_grad():
        hidden = model(pool_ids, attention_mask=pool_mask, use_cache=False,
                       output_hidden_states=True).hidden_states[-1]
    plain = hidden.mean(dim=1)
    weights = pool_mask.unsqueeze(-1).to(hidden.dtype)
    masked = (hidden*weights).sum(dim=1)/weights.sum(dim=1)
    padding = {"input_ids": pool_ids.tolist(), "attention_mask": pool_mask.tolist(),
               "pad_hidden_l2": hidden[0,2:].norm(dim=-1).tolist(),
               "plain_mean_first4": plain[:,:4].tolist(),
               "masked_mean_first4": masked[:,:4].tolist(),
               "l2_between_pooling": (plain-masked).norm(dim=-1).tolist()}
    serial_cache = {}
    for name, item in [("official_capacity",cache_exact),("one_spare_slot",cache_spare)]:
        serial_cache[name] = {k:v for k,v in item.items() if k not in ["matrices","reference"]}
        serial_cache[name]["matrices"] = {str(k):v.tolist() for k,v in item["matrices"].items()}
        serial_cache[name]["reference"] = {str(k):v.tolist() for k,v in item["reference"].items()}
    result = {"seed": seed, "transformers": transformers.__version__, "torch": torch.__version__,
              "model": "randomly initialized Gemma2; 4 blocks, hidden 16, vocab 19",
              "input_ids": prompt.tolist(), "hidden_states": index,
              "final_state_vs_last_block_max_abs": final_gap,
              "cache": serial_cache, "padding": padding}
    (output_dir/"tiny-gemma-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10.5,5.8), layout="constrained")
    labels = ["0\nembedding×4", "1\nblock 0 後", "2\nblock 1 後", "3\nblock 2 後", "4\nfinal norm 後"]
    values = [row["last_token_l2"] for row in index]
    ax.bar(range(5), values, color=["#64748b"]+["#007c91"]*3+["#d55e00"])
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("最後位置向量的 L2 長度")
    ax.set_title("4 個 block 回傳 5 份 hidden states")
    for i,v in enumerate(values):
        ax.text(i,v+.06,f"{v:.3f}",ha="center",fontsize=11)
    ax.set_ylim(0,max(values)*1.18)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(asset_dir/"hidden-state-index.png",dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(11.2,9.5),layout="constrained")
    mats = [cache_exact["reference"][0], cache_exact["matrices"][0],
            cache_spare["matrices"][0], cache_exact["matrices"][0]-cache_exact["reference"][0]]
    titles = ["完整前向：local head", "原作業容量：local head",
              "多留一格：local head", "原作業 local - 完整前向"]
    labels = [f"{i}: ID {token}" for i,token in enumerate(cache_exact["processed"])]
    for panel,(ax,m,title) in enumerate(zip(axes.flat,mats,titles)):
        if panel == 3:
            span = max(float(np.abs(m).max()),1e-8)
            im=ax.imshow(m,vmin=-span,vmax=span,cmap="RdBu_r")
            fig.colorbar(im,ax=ax,shrink=.8,label="權重差")
        else:
            im=ax.imshow(m,vmin=0,vmax=1,cmap="viridis")
        ax.set_title(title,fontsize=14)
        xlabels = [f"slot {i}" for i in range(len(labels))] if panel in [1,3] else labels
        ax.set_xticks(range(len(labels)),xlabels,rotation=45,ha="right",fontsize=10)
        ax.set_yticks(range(len(labels)),labels,fontsize=10)
        ax.set_xlabel("快取欄位（末列發生輪轉）" if panel in [1,3] else "Key 位置");ax.set_ylabel("Query 位置")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j,i,(f"{m[i,j]:+.4f}" if panel==3 else f"{m[i,j]:.2f}"),ha="center",va="center",
                        color=("black" if abs(m[i,j])<span*.6 else "white") if panel==3 else ("black" if m[i,j]>.6 else "white"),fontsize=9)
    fig.suptitle("先對齊處理過的 token，再比較快取與完整前向",fontsize=16)
    fig.savefig(asset_dir/"cache-attention-alignment.png",dpi=150)
    plt.close(fig)
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=303)
    p.add_argument("--output-dir");p.add_argument("--asset-dir")
    a=p.parse_args()
    r=run(a.seed,a.output_dir,a.asset_dir)
    print(json.dumps({"transformers":r["transformers"],"hidden_states":r["hidden_states"],
                      "final_gap":r["final_state_vs_last_block_max_abs"],
                      "cache_differences":{k:v["max_abs_difference"] for k,v in r["cache"].items()},
                      "padding":r["padding"]},ensure_ascii=False,indent=2))
