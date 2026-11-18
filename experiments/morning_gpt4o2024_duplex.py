"""小型同步雙聲道網路。CPU、兩層、共享權重、causal self/cross attention。

目標是跑出 edge CE、延遲 duration L1、交換對稱與時間因果性。
資料是指定的整數碼，0 在此實驗表示安靜。
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from morning_gpt4o2024_mechanics import run_lengths

class SharedDuplexBlock(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.cross_norm = nn.LayerNorm(width)
        self.ff_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, width*2), nn.ReLU(), nn.Linear(width*2, width))

    def forward(self, channels, mask, capture=False):
        own = []
        for x in channels:
            z = self.self_norm(x)
            update, _ = self.self_attention(z, z, z, attn_mask=mask, need_weights=False)
            own.append(x+update)
        crossed, attention = [], []
        for c, x in enumerate(own):
            # Both directions read the saved self-attention outputs.
            other = own[1-c]
            update, weights = self.cross_attention(self.cross_norm(x), other, other,
                attn_mask=mask, need_weights=capture, average_attn_weights=True)
            crossed.append(x+update)
            attention.append(weights)
        output = [x+self.ff(self.ff_norm(x)) for x in crossed]
        return output, attention

class TinyDuplex(nn.Module):
    def __init__(self, vocab=7, length=20, width=32, heads=4, layers=2):
        super().__init__()
        self.bos = vocab-1
        self.width = width
        self.embedding = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(length, width)
        self.blocks = nn.ModuleList([SharedDuplexBlock(width, heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.unit_head = nn.Linear(width, vocab, bias=False)
        self.unit_head.weight = self.embedding.weight
        self.duration_head = nn.Linear(width, 1)
        nn.init.normal_(self.embedding.weight, std=.1)
        nn.init.normal_(self.positions.weight, std=.02)

    def forward(self, target, capture=False):
        # The row at t receives BOS for t=0, then actual units only through t-1.
        shifted = torch.full_like(target, self.bos)
        shifted[:, :, 1:] = target[:, :, :-1]
        n = target.shape[-1]
        pos = self.positions(torch.arange(n, device=target.device))
        states = [self.embedding(shifted[:, c])*math.sqrt(self.width)+pos for c in range(2)]
        forbidden = torch.ones(n, n, dtype=torch.bool, device=target.device).triu(1)
        attention = None
        for block in self.blocks:
            states, attention = block(states, forbidden, capture)
        hidden = torch.stack([self.final_norm(x) for x in states], dim=1)
        return self.unit_head(hidden), self.duration_head(hidden).squeeze(-1), attention

def toy_dialogues():
    a = [2]*3+[0]*2+[4]*3+[0]*4+[1]*2+[0]*6
    b = [0]*2+[3]*2+[0]*5+[5]*3+[0]*2+[3]*2+[0]*4
    rows = []
    for shift in range(6):
        aa = ([0]*shift+a)[:20]
        bb = ([0]*shift+b)[:20]
        rows.extend([[aa, bb], [bb, aa]])
    return torch.tensor(rows, dtype=torch.long)

def target_indices(target, delay=1):
    indices = []
    for channel in range(2):
        edge_rows, edge_times, edge_values = [], [], []
        dur_rows, dur_times, durations = [], [], []
        for row in range(target.shape[0]):
            runs = run_lengths(target[row, channel].tolist())
            for time, value, duration in zip(runs["starts"], runs["units"], runs["durations"]):
                edge_rows.append(row)
                edge_times.append(time)
                edge_values.append(value)
                if time+delay < target.shape[-1]:
                    dur_rows.append(row)
                    dur_times.append(time+delay)
                    durations.append(duration)
        indices.append({
            "edge_rows": torch.tensor(edge_rows), "edge_times": torch.tensor(edge_times),
            "edge_values": torch.tensor(edge_values), "duration_rows": torch.tensor(dur_rows),
            "duration_times": torch.tensor(dur_times), "durations": torch.tensor(durations, dtype=torch.float32),
        })
    return indices

def objective(logits, durations, indices):
    edge_losses, duration_losses = [], []
    for channel, index in enumerate(indices):
        selected_logits = logits[index["edge_rows"], channel, index["edge_times"]]
        selected_durations = durations[index["duration_rows"], channel, index["duration_times"]]
        edge_losses.append(F.cross_entropy(selected_logits, index["edge_values"]))
        duration_losses.append(F.l1_loss(selected_durations, index["durations"]))
    edge = torch.stack(edge_losses).mean()
    duration = torch.stack(duration_losses).mean()
    return edge+duration, edge, duration

def edge_autograd(config):
    target = torch.tensor(config["edge_units"], dtype=torch.long)
    probabilities = torch.tensor(config["edge_true_probs"], dtype=torch.float64)
    vocab = max(config["edge_units"])+1
    full = ((1-probabilities)/(vocab-1)).repeat(vocab, 1).T
    full[torch.arange(len(target)), target] = probabilities
    logits = full.log().detach().requires_grad_()
    edge = torch.tensor(run_lengths(config["edge_units"])["starts"])
    loss = F.cross_entropy(logits[edge], target[edge])
    loss.backward()
    return {
        "loss": loss.item(),
        "direct_true_logit_grad": logits.grad[torch.arange(len(target)), target].tolist(),
        "row_absolute_gradient_sum": logits.grad.abs().sum(dim=-1).tolist(),
    }

def train_and_check(config):
    torch.set_num_threads(2)
    torch.manual_seed(config["toy_seed"])
    target = toy_dialogues()
    model = TinyDuplex()
    indices = target_indices(target, config["duration_delay"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["toy_learning_rate"])
    history = []
    for step in range(config["toy_train_steps"]+1):
        logits, duration, _ = model(target)
        loss, edge, dur = objective(logits, duration, indices)
        history.append({"step": step, "total": loss.item(), "edge": edge.item(), "duration": dur.item()})
        if step < config["toy_train_steps"]:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        base_logits, base_duration, attention = model(target[:1], capture=True)
        swapped_logits, swapped_duration, _ = model(target[:1].flip(1), capture=True)
        future = target[:1].clone()
        cut = 9
        future[:, :, cut:] = (future[:, :, cut:]+1) % 6
        changed_future_logits, changed_future_duration, _ = model(future, capture=True)
        # Both raw targets are changed starting at frame 9. Output frames 0..9
        # still see exactly the same shifted prefix through frame 8.
        previous_other = target[:1].clone()
        previous_other[:, 1, :cut] = (previous_other[:, 1, :cut]+1) % 6
        changed_other_logits, _, _ = model(previous_other, capture=True)
        a_attention = attention[0][0]
        forbidden = torch.ones_like(a_attention, dtype=torch.bool).triu(1)
        channel_details = []
        all_logits, all_duration, _ = model(target)
        for channel, index in enumerate(indices):
            p = all_logits[index["edge_rows"], channel, index["edge_times"]].argmax(-1)
            d = all_duration[index["duration_rows"], channel, index["duration_times"]]
            channel_details.append({
                "edge_count": len(index["edge_values"]),
                "duration_count": len(index["durations"]),
                "edge_accuracy": float((p==index["edge_values"]).float().mean()),
                "duration_mae": float((d-index["durations"]).abs().mean()),
            })
    return {
        "architecture": {"layers": 2, "heads": 4, "width": 32, "vocab_with_bos": 7,
                         "shared_channel_weights": True, "input_output_embedding_tied": True,
                         "parameter_count": sum(p.numel() for p in model.parameters())},
        "training": {"sequences": len(target), "frames": target.shape[-1],
                     "steps": config["toy_train_steps"], "seed": config["toy_seed"],
                     "loss_reduction": "mean of two channel means; edge CE + duration L1",
                     "history": history, "per_channel": channel_details},
        "checks": {
            "changed_target_from_frame": cut,
            "unchanged_output_frames_inclusive": [0, cut],
            "future_unit_logits_max_difference": float((base_logits[:, :, :cut+1]-changed_future_logits[:, :, :cut+1]).abs().max()),
            "future_duration_max_difference": float((base_duration[:, :, :cut+1]-changed_future_duration[:, :, :cut+1]).abs().max()),
            "swap_unit_logits_max_difference": float((base_logits.flip(1)-swapped_logits).abs().max()),
            "swap_duration_max_difference": float((base_duration.flip(1)-swapped_duration).abs().max()),
            "other_channel_past_changes_own_logit_max": float((base_logits[:, 0, cut:]-changed_other_logits[:, 0, cut:]).abs().max()),
            "forbidden_cross_attention_max": float(a_attention[forbidden].abs().max()),
        },
        "sample": {"targets": target[0].tolist(), "edge_predictions": base_logits[0].argmax(-1).tolist(),
                   "duration_predictions": base_duration[0].tolist(),
                   "last_layer_cross_attention_a_to_b": a_attention.tolist()},
        "autograd": edge_autograd(config),
    }
