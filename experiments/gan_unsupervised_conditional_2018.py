"""CycleGAN 2018: inspect a four-point semantic permutation and a small hidden channel.
Run: python experiments/gan_unsupervised_conditional_2018.py
Only NumPy and Pillow are used; no model weights or training data are downloaded.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-unsupervised-conditional-2018"
FIG = ROOT / "assets/diagrams/gan-unsupervised-conditional-2018"

def flip_first(z):
    result = np.array(z, dtype=float, copy=True)
    result[..., 0] = 1.0 - result[..., 0]
    return result

def latent_permutation(p_x=None, p_y=None):
    # Each row is [glasses, smiling]; the names refer to the visible attributes.
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = x.copy()
    px = np.full(4, 0.25) if p_x is None else np.asarray(p_x, dtype=float)
    py = np.full(4, 0.25) if p_y is None else np.asarray(p_y, dtype=float)
    enc_x, dec_x = lambda a: a.copy(), lambda a: a.copy()
    enc_y, dec_y = flip_first, flip_first
    g = lambda a: dec_y(enc_x(a))
    f = lambda a: dec_x(enc_y(a))
    # flip_first maps indices [0,1,2,3] to [2,3,0,1].
    latent_y_mass = py[[2, 3, 0, 1]]
    tv = 0.5 * np.abs(px - latent_y_mass).sum()
    return {
        "rows": [
            {"x": a.astype(int).tolist(), "g_x": b.astype(int).tolist(),
             "f_g_x": c.astype(int).tolist()}
            for a, b, c in zip(x, g(x), f(g(x)))
        ],
        "self_reconstruction_mae": float(
            (np.abs(dec_x(enc_x(x))-x).mean() + np.abs(dec_y(enc_y(y))-y).mean()) / 2),
        "two_way_cycle_mae": float(
            (np.abs(f(g(x))-x).mean() + np.abs(g(f(y))-y).mean()) / 2),
        "two_way_code_consistency_mae": float(
            (np.abs(enc_y(g(x))-enc_x(x)).mean()
             + np.abs(enc_x(f(y))-enc_y(y)).mean()) / 2),
        "glasses_preservation_rate": float(np.mean(g(x)[:, 0] == x[:, 0])),
        "latent_x_mass": px.tolist(), "latent_y_mass": latent_y_mass.tolist(),
        "latent_total_variation": float(tv),
        "optimal_domain_accuracy_balanced": float(0.5 * (1 + tv)),
    }

def hidden_channel(epsilon=0.001):
    # An explicit arithmetic channel, with no trained network.
    original = np.arange(64, dtype=float).reshape(8, 8) / 63
    encoded = 0.5 + epsilon * (2 * original - 1)
    decoded = ((encoded - 0.5) / epsilon + 1) / 2
    quantized = np.round(encoded * 255) / 255
    decoded_quantized = np.clip(((quantized - 0.5) / epsilon + 1) / 2, 0, 1)
    return {
        "epsilon": epsilon, "encoded_min": float(encoded.min()),
        "encoded_max": float(encoded.max()),
        "unquantized_mae": float(np.abs(decoded-original).mean()),
        "quantized_mae": float(np.abs(decoded_quantized-original).mean()),
        "unique_8bit_values": int(np.unique(np.round(encoded * 255)).size),
    }, (original, encoded, decoded, decoded_quantized)

def stargan_label_example(source=(0,0,1,0,1), target=(1,0,0,1,1),
                          predicted_known=(0.1,0.2,0.8,0.1,0.9)):
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    predicted_known = np.asarray(predicted_known, dtype=float)
    # Mean BCE across the five known CelebA attributes in the lecture diagram.
    bce = -np.mean(source*np.log(predicted_known) + (1-source)*np.log(1-predicted_known))
    return {
        "attribute_order": ["Black", "Blond", "Brown", "Male", "Young"],
        "source": source.astype(int).tolist(),
        "target": target.astype(int).tolist(),
        "source_full_condition": np.r_[source, np.zeros(5), [1, 0]].astype(int).tolist(),
        "target_full_condition": np.r_[target, np.zeros(5), [1, 0]].astype(int).tolist(),
        "known_attribute_mean_bce": float(bce),
        "unknown_rafd_terms_in_loss": 0,
        "domains_4": {"unordered_pairs": 6, "directed_generators_if_separate": 12},
    }

def draw_hidden_channel(arrays, metrics):
    FIG.mkdir(parents=True, exist_ok=True)
    width, height = 1440, 430
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype("arial.ttf", 22)
    font = ImageFont.truetype("arial.ttf", 18)
    labels = ["Source x", "Encoded G(x)", "Decoded F(G(x))", "8-bit roundtrip"]
    for i, (a, label) in enumerate(zip(arrays, labels)):
        x = 28 + i * 360
        tile = Image.fromarray(np.uint8(np.clip(a, 0, 1)*255), mode="L").resize(
            (300, 300), Image.Resampling.NEAREST).convert("RGB")
        canvas.paste(tile, (x, 60))
        draw.rectangle((x, 60, x+299, 359), outline="#8995a3", width=1)
        draw.text((x, 24), label, fill="#101827", font=title_font)
        caption = ["0 to 1",
                   "0.499 to 0.501",
                   "MAE < 1e-12",
                   f"MAE = {metrics['quantized_mae']:.6f}"][i]
        draw.text((x, 376), caption, fill="#263347", font=font)
    canvas.save(FIG / "hidden-channel.png")
    return "assets/diagrams/gan-unsupervised-conditional-2018/hidden-channel.png"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uniform = latent_permutation()
    skewed = latent_permutation([0.35,0.35,0.15,0.15], [0.35,0.35,0.15,0.15])
    hidden, arrays = hidden_channel()
    result = {
        "uniform_latent_permutation": uniform,
        "skewed_latent_permutation": skewed,
        "hidden_channel": hidden,
        "epsilon_sweep": [hidden_channel(e)[0] for e in [0.0001,0.001,0.01,0.05]],
        "stargan_labels": stargan_label_example(),
        "figure": draw_hidden_channel(arrays, hidden),
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result

if __name__ == "__main__":
    main()
