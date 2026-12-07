"""Reproduce the public 2021 historical and 2022 DCT homework files."""
from pathlib import Path
import json, sys, subprocess, shutil, importlib.util, math
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dct, dctn

ROOT = Path(__file__).resolve().parents[1]
SRC22 = ROOT / "sources/code/la2022-cosine-transform-official"
SRC21 = ROOT / "sources/code/la2021-cosine-transform-20211122"
EARLY = ROOT / "sources/code/la2022-cosine-transform-public"
LAB = ROOT / "assets/labs/la2022-dct"
LAB21 = ROOT / "assets/labs/la2021-dct-historical"
FIG = ROOT / "assets/diagrams/cosine-transform-2022"
for p in [LAB / "completed", LAB / "original", LAB / "data", LAB / "early-source", LAB / "outputs", LAB21 / "completed", LAB21 / "outputs", FIG]:
    p.mkdir(parents=True, exist_ok=True)
for name in ["README.md", "p1.py", "p2.py", "p3.py"]:
    shutil.copyfile(SRC22 / name, LAB / "original" / name)
for p in (SRC22 / "example_data").iterdir():
    shutil.copyfile(p, LAB / "data" / p.name)
for name in ["p3_gen.py", "p3.py"]:
    shutil.copyfile(EARLY / name, LAB / "early-source" / name)
shutil.copyfile(EARLY / "example_data/test2.png", LAB / "early-source/test2.png")

p1 = (SRC22 / "p1.py").read_text(encoding="utf-8")
p1 = p1.replace("    # TODO\n    # implement cosine transform\n    return a",
                "    return B.T @ x")
p1 = p1.replace("    # TODO\n    # implement inverse cosine transform\n    return x",
                "    return B @ a")
p1 = p1.replace("    # TODO\n    return B",
"""    n = np.arange(N)[:, None]
    k = np.arange(N)[None, :]
    B = np.sqrt(2.0 / N) * np.cos(np.pi * (n + 0.5) * k / N)
    B[:, 0] = 1.0 / np.sqrt(N)
    return B""")
p1 = p1.replace("""    # TODO
    # filter original waveform to f1-only and f3-only time-domain waveform
    # f1 = ...
    # f3 = ...""",
"""    x = np.loadtxt(signal_path)
    B = gen_basis(len(x))
    a = CosineTrans(x, B)
    peaks = np.sort(np.argsort(-np.abs(a), kind="stable")[:5])
    a1 = np.zeros_like(a)
    a3 = np.zeros_like(a)
    a1[peaks[0]] = a[peaks[0]]
    a3[peaks[2]] = a[peaks[2]]
    f1 = InvCosineTrans(a1, B)
    f3 = InvCosineTrans(a3, B)""")
p2 = (SRC22 / "p2.py").read_text(encoding="utf-8")
p2 = p2.replace("    # TODO\n    # implement 2D DCT\n    return",
"""    return np.stack(
        [B.T @ I[:, :, c] @ B for c in range(I.shape[2])], axis=2
    )""")
p2 = p2.replace("    # TODO\n    # implement 2D iDCT\n    return",
"""    return np.stack(
        [B @ a[:, :, c] @ B.T for c in range(a.shape[2])], axis=2
    )""")
p3 = (SRC22 / "p3.py").read_text(encoding="utf-8").replace(
    "  # TODO:", "  # Restore the two spatial frequency axes; keep the color axis.\n  A = A.swapaxes(0, 1)[::-1, ::-1, :]"
)
for name, text in [("p1.py", p1), ("p2.py", p2), ("p3.py", p3)]:
    (LAB / "completed" / name).write_text(text, encoding="utf-8")

p221 = (SRC21 / "p2.py").read_text(encoding="utf-8")
p221 = p221.replace("    # TODO\n    # implement 2D DCT\n    return",
"""    # The official grayscale PNG is loaded as three identical BGR channels.
    return B.T @ I[:, :, 0] @ B""")
p221 = p221.replace("    # TODO\n    # implement 2D iDCT\n    return",
                    "    return B @ a @ B.T").replace(".astype(np.float)", ".astype(float)")
(LAB21 / "completed/p1.py").write_text(p1, encoding="utf-8")
(LAB21 / "completed/p2.py").write_text(p221, encoding="utf-8")

run_records = []
commands = [
    ("2022-p1", LAB / "completed/p1.py", LAB / "data/test.txt", LAB / "outputs/p1"),
    ("2022-p2-color", LAB / "completed/p2.py", LAB / "data/JPEG_example.png", LAB / "outputs/jpeg-color"),
    ("2022-p2-gray", LAB / "completed/p2.py", LAB / "data/test.png", LAB / "outputs/jpeg-gray"),
    ("2022-p3", LAB / "completed/p3.py", LAB / "data/messed.png", LAB / "outputs/recovery"),
    ("2021-p1", LAB21 / "completed/p1.py", SRC21 / "example_data/test.txt", LAB21 / "outputs/p1"),
    ("2021-p2", LAB21 / "completed/p2.py", SRC21 / "example_data/test.png", LAB21 / "outputs/jpeg"),
]
for label, program, input_path, out in commands:
    out.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, str(program), str(input_path.relative_to(ROOT)), str(out.relative_to(ROOT))],
                            cwd=ROOT, capture_output=True, text=True, timeout=180)
    record = {"label": label, "program": program.relative_to(ROOT).as_posix(),
              "input": input_path.relative_to(ROOT).as_posix(),
              "output_directory": out.relative_to(ROOT).as_posix(),
              "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    run_records.append(record)
    print(json.dumps(record), flush=True)
    result.check_returncode()

sys.path.insert(0, str(LAB / "completed"))
import p1 as completed_p1
import p2 as completed_p2

B = completed_p1.gen_basis(1000)
x = np.loadtxt(LAB / "data/test.txt")
a = completed_p1.CosineTrans(x, B)
peaks = np.sort(np.argsort(-np.abs(a), kind="stable")[:5])
a1 = np.zeros_like(a); a3 = np.zeros_like(a)
a1[peaks[0]] = a[peaks[0]]; a3[peaks[2]] = a[peaks[2]]
f1 = B @ a1; f3 = B @ a3
Q = np.array([
 [16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
 [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
 [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
 [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]
], dtype=float) * 0.6
B8 = completed_p1.gen_basis(8)
jpeg = {}
images = {}
for label, filename, output_name in [
    ("color", "JPEG_example.png", "jpeg-color"),
    ("gray", "test.png", "jpeg-gray"),
]:
    image = cv2.imread(str((LAB / "data" / filename).relative_to(ROOT))).astype(float)
    h, w, channels = image.shape
    hp, wp = h // 8 * 8, w // 8 * 8
    restored = np.zeros((hp, wp, channels))
    zeros = np.zeros(channels, dtype=np.int64)
    first = None
    for row in range(0, hp, 8):
        for col in range(0, wp, 8):
            original = image[row:row+8, col:col+8, :] - 128
            coeff = completed_p2.CosineTrans2d(B8, original)
            quant = np.rint(coeff / Q[:, :, None])
            zeros += np.count_nonzero(quant == 0, axis=(0, 1))
            result = completed_p2.InvCosineTrans2d(B8, quant * Q[:, :, None]) + 128
            restored[row:row+8, col:col+8, :] = result
            if first is None:
                first = {
                    "means_BGR": np.mean(original + 128, axis=(0, 1)).tolist(),
                    "dc_BGR": coeff[0, 0, :].tolist(),
                    "quantized_dc_BGR": quant[0, 0, :].astype(int).tolist(),
                    "nonzero_BGR": np.count_nonzero(quant, axis=(0, 1)).tolist(),
                    "mse_BGR": np.mean((result - (original + 128))**2, axis=(0, 1)).tolist(),
                    "max_difference_from_scipy_dctn": float(np.max(np.abs(coeff-dctn(original, type=2, norm="ortho", axes=(0,1))))),
                }
    saved = cv2.imread(str((LAB / "outputs" / output_name / "JPEG_reconstructed.png").relative_to(ROOT)))
    region = image[:hp, :wp, :]
    processed_count = hp * wp * channels
    nz = processed_count - int(zeros.sum())
    float_mse = float(np.mean((restored - region)**2))
    saved_mse = float(np.mean((saved.astype(float) - region)**2))
    jpeg[label] = {
        "input_shape_HWC": list(image.shape), "output_shape_HWC": list(saved.shape),
        "blocks": hp//8 * (wp//8), "dropped_rows": h-hp, "dropped_columns": w-wp,
        "discarded_pixels": h*w-hp*wp, "original_coefficients": h*w*channels,
        "processed_coefficients": processed_count, "nonzero_coefficients": nz,
        "nonzero_BGR": (hp*wp-zeros).tolist(),
        "original_program_printed_fraction": 1-float(zeros.sum())/(h*w*channels),
        "actual_nonzero_fraction_on_processed_region": nz/processed_count,
        "floating_mse": float_mse, "saved_uint8_mse": saved_mse,
        "floating_psnr": 10*math.log10(255**2/float_mse),
        "saved_uint8_psnr": 10*math.log10(255**2/saved_mse),
        "saved_matches_round_clip_max_difference": int(np.max(np.abs(saved.astype(int)-np.clip(np.rint(restored),0,255).astype(int)))),
        "first_block": first,
    }
    images[label] = (image, restored, saved)

messed = cv2.imread(str((LAB / "data/messed.png").relative_to(ROOT)), cv2.IMREAD_GRAYSCALE).astype(float)
clean = cv2.imread(str((LAB / "early-source/test2.png").relative_to(ROOT)), cv2.IMREAD_GRAYSCALE).astype(float)
B702 = completed_p1.gen_basis(702)
Am = B702.T @ (messed - 128) @ B702
A = Am.T[::-1, ::-1]
restored = B702 @ A @ B702.T + 128
saved = cv2.imread(str((LAB / "outputs/recovery/reconstructed.png").relative_to(ROOT)), cv2.IMREAD_GRAYSCALE)
cleanA = B702.T @ (clean - 128) @ B702
generated_float = B702 @ cleanA.T[::-1, ::-1] @ B702.T + 128
generated_saved = np.clip(np.rint(generated_float), 0, 255).astype(np.uint8)
generated_errors = generated_saved.astype(int) - messed.astype(int)
recovery = {
    "shape": list(messed.shape),
    "reconstructed_shape": list(saved.shape),
    "official_messed_vs_early_generator_saved_mse": float(np.mean(generated_errors.astype(float)**2)),
    "official_messed_vs_early_generator_saved_max_abs": int(np.max(np.abs(generated_errors))),
    "official_messed_vs_early_generator_saved_differing_pixels": int(np.count_nonzero(generated_errors)),
    "generated_float_min_max": [float(generated_float.min()),float(generated_float.max())],
    "generated_below_zero": int(np.count_nonzero(generated_float < 0)),
    "generated_above_255": int(np.count_nonzero(generated_float > 255)),
    "floating_recovery_mse_to_early_clean": float(np.mean((restored-clean)**2)),
    "saved_recovery_mse_to_early_clean": float(np.mean((saved.astype(float)-clean)**2)),
    "saved_recovery_max_abs_to_early_clean": int(np.max(np.abs(saved.astype(int)-clean.astype(int)))),
    "floating_recovery_min_max": [float(restored.min()),float(restored.max())],
    "orthogonal_roundtrip_max_abs": float(np.max(np.abs(B702 @ (B702.T @ (clean-128) @ B702) @ B702.T +128 -clean))),
    "double_permutation_max_abs": float(np.max(np.abs(A.T[::-1,::-1]-Am))),
    "coefficient_energy_before_after_permutation": [float(np.sum(Am**2)),float(np.sum(A**2))],
    "coefficient_error_energy": float(np.sum((A-cleanA)**2)),
    "pixel_error_energy": float(np.sum((restored-clean)**2)),
    "generator_png_error_energy": float(np.sum((messed-generated_float)**2)),
    "saved_matches_round_clip_max_difference": int(np.max(np.abs(saved.astype(int)-np.clip(np.rint(restored),0,255).astype(int)))),
}
results = {
    "date": "2026-11-24", "source_year": 2022,
    "runtime": {"python": sys.version.split()[0], "numpy":np.__version__,"opencv":cv2.__version__},
    "runs": run_records,
    "p1": {"n":len(x), "first_values":x[:4].tolist(),
        "top_indices_sorted_by_frequency":peaks.tolist(),
        "signed_coefficients":a[peaks].tolist(),
        "f1_first_three":f1[:3].tolist(), "f3_first_three":f3[:3].tolist(),
        "max_difference_from_scipy_dct":float(np.max(np.abs(a-dct(x,type=2,norm="ortho")))),
        "roundtrip_max_abs":float(np.max(np.abs(B@a-x)))},
    "p2": jpeg, "p3": recovery,
}
(LAB / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
(LAB21 / "run-results.json").write_text(json.dumps([r for r in run_records if r["label"].startswith("2021")],ensure_ascii=False,indent=2),encoding="utf-8")

fig, axes = plt.subplots(3, 1, figsize=(10, 7.3), constrained_layout=True)
axes[0].plot(np.arange(120), x[:120], lw=1); axes[0].set_title("2022 input: first 120 of 1000 samples")
axes[1].plot(np.abs(a), lw=.8); axes[1].set_ylim(0, float(np.abs(a).max()) * 1.2)
for k in peaks: axes[1].annotate(str(k), (k, abs(a[k])), xytext=(0,6), textcoords="offset points", ha="center")
axes[1].set_title("DCT coefficient magnitudes"); axes[1].set_xlabel("k")
axes[2].plot(f1[:120],label="f1: k=80"); axes[2].plot(f3[:120],label="f3: k=204",alpha=.8)
axes[2].legend(); axes[2].set_xlabel("sample n")
fig.savefig(FIG/"01-signal-peaks.png",dpi=150);plt.close(fig)

original, color_float, color_saved = images["color"]
hp,wp=color_saved.shape[:2]
fig, axes = plt.subplots(1,3,figsize=(13,5.6),constrained_layout=True)
axes[0].imshow(original.astype(np.uint8)[:,:,::-1]); axes[0].axhline(hp-.5,color="#ffcc22",lw=2);axes[0].axvline(wp-.5,color="#ffcc22",lw=2)
axes[0].set_title("Input 774 x 620\nbottom 6 rows / right 4 columns cropped")
axes[1].imshow(color_saved[:,:,::-1]);axes[1].set_title("2022 completed p2.py\n768 x 616, QF = 70")
error=np.mean(np.abs(color_float-original[:hp,:wp]),axis=2)
im=axes[2].imshow(error,cmap="inferno",vmin=0,vmax=np.percentile(error,99))
axes[2].set_title("Mean absolute error across BGR\nsame 768 x 616 region")
fig.colorbar(im,ax=axes[2],fraction=.05)
for ax in axes: ax.set_xticks([]);ax.set_yticks([])
fig.savefig(FIG/"02-color-reconstruction.png",dpi=140);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
for ax,array,title in zip(axes,[messed,saved,clean],
 ["Official messed.png","Completed p3.py","Earlier generator source: test2.png"]):
    ax.imshow(array,cmap="gray",vmin=0,vmax=255);ax.set_title(title);ax.axis("off")
fig.savefig(FIG/"03-frequency-restoration.png",dpi=140);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
vmax=float(np.log1p(np.abs(Am)).max())
for ax,coeff,title in zip(axes,[Am,A],["Before reordering","After transpose + both axis reversals"]):
    im=ax.imshow(np.log1p(np.abs(coeff)),cmap="magma",vmin=0,vmax=vmax)
    ax.set_title(title);ax.set_xlabel("column-frequency index");ax.set_ylabel("row-frequency index")
fig.colorbar(im,ax=axes,shrink=.8,label="log(1 + |coefficient|)")
fig.savefig(FIG/"04-frequency-axes.png",dpi=140);plt.close(fig)
small=np.arange(1,10).reshape(3,3); small_F=small.T[::-1,::-1]
fig,axes=plt.subplots(1,2,figsize=(7,3.5),constrained_layout=True)
for ax,matrix,title in zip(axes,[small,small_F],["A","F(A) = J A^T J"]):
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=10)
    for (r,c),v in np.ndenumerate(matrix):ax.text(c,r,str(v),ha="center",va="center",fontsize=20,color="white" if v>=6 else "black")
    ax.set_title(title);ax.set_xticks(range(3));ax.set_yticks(range(3))
fig.savefig(FIG/"05-permutation-example.png",dpi=160);plt.close(fig)
print(json.dumps({k:v for k,v in results.items() if k != "runs"},ensure_ascii=False,indent=2),flush=True)
