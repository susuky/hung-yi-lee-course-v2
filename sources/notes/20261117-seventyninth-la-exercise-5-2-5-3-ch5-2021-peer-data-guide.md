# 第 79 篇獨立互審資料

## 穩定核心與主數據

- lesson：eigenbasis-diagonalization-exercises-2021
- 核心：experiments/eigenbasis_diagonalization2021.py
- main：output/eigenbasis-diagonalization-exercises-2021/main/results.json 與 arrays.npz
- 原實際程序：9fc5e3e5b1814853a19a8df71586d911；已由 cc1cb12ced2b4101a2d892db02ff6f10 觀察 completed / actual exit 0。
- 40 cases、326 arrays、2,065 exact/numeric values。沿保存值覆算，不重跑 main_cases。
- 核心介面 core.run(kind, **settings) 回傳 kind、settings、matrices（SymPy Matrix）、facts。
- 保存 JSON 的 cases[name].matrices[key] 有 shape 與 exact string data；NPZ 用 name__key，保留相同 shape。
- core.load(directory) 讀回 packet；core.save(packets,directory) 保存。
- 係數列統一由最高次到常數；特徵多項式採 det(A−tI)。
- 核心 P 是特徵向量基底；similarity 的 S 是官方第85題的換座標矩陣 P。正文會維持來源記號，另外以 V 表示特徵基底。
- cube_root 使用 SymPy real_root(value,3)，含負數、零與非完全立方數。數值對照同時保留精確根式。
- multiplicity 的 geometric 中 None 表示未指定；已指定維度視為確切幾何維度。diagonalizable=True 時對應代數重數相等，False 時採下界並構造相應 Jordan witness。
- commuting 在可交換時逐個 A 特徵空間計算 B 的限制，再於該空間求共同特徵向量；共同基底不足時 facts 清楚記錄。
- restriction 的 W 必須為欄獨立的基底，invariant 由 rank[W,AW]=rankW 判定；成立時保存 AW=WT、補足基底與分塊矩陣。
- projectors 按互異特徵值分組，用 Lagrange 多項式求投影；可含重根。
- basis_freedom 接受任意可逆 H，並直接報告新座標矩陣是否仍對角化。
- 所有空矩陣形狀由 shape 明記。

## 來源

- 完整作者閱讀：sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-source-reading.json
- 採用官方原頁：sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-selected-pages.json（10 頁；13 頁主 PDF 已全 native）
- root 精算：sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-root-official-numerics.json
- PDF 5.3／Chapter 5 只有官方 PDF 連結；5.2 為第 78 篇的銜接來源。
- _M_CzU7iwRI 完整 25 cues、128 候選幀／5 contacts、作者 8 native 已讀；內容是 5.2 Q81／Q83，原幀收於第 78 篇，整片完成歸本批。
- legacy-la2021-fall-t02-r021-2 仍 blocked，官方 Drive viewer/download HTTP404。新講義的 5.3 與 Chapter 5 以官方原頁及精確實算撰寫。

Notebook 預設、全欄改參與圖面路徑完成後會補入此檔。

## Executed notebooks and all editable fields

Default original process 3d02d134bf3349c6bf6cc79345bdc7c7, modified original 8630d5c95f694828ba35de17477827b0: both observed completed/exit 0. Each 49 cells, 24 code, 23 controls, 63 fields, 26 PNG; modified changes all 63 fields. No cell errors or stderr.

Public: notebooks/eigenbasis-diagonalization-exercises-2021.ipynb.
Modified: .qa/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-modified.ipynb.

Data: experiments/output/eigenbasis-diagonalization-exercises-2021/notebook-{default,modified}/data/{results.json,arrays.npz,counts.json}. Default 23 cases/192 arrays/1236 values; modified 23/194/975. Same exact schema as main. controls.json one level above data. Workspaces .qa/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-{default,modified}/eigenbasis_lab.

Reports: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-{default,modified}-run.json and -text.json; native outputs sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-{default,modified}-images/cell-NNN-XX.png.

Spec .qa/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-spec.json; generator .qa/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-notebook-build-execute.py. Setup cell index 1 embeds full core and figures; editable code indices 3,5,...47. Each remember(name,p,settings) replaces only that exact named packet, saves exact JSON and NPZ. Each control can be rerun separately after setup.

- Cell 3: eigen_route, kind eigen_route, fields P, values, coordinates, power.
- Cell 5: similarity, kind similarity, fields P, values, S.
- Cell 7: cube_root, kind cube_root, fields P, values.
- Cell 9: cube_alternatives, kind cube_alternatives, fields P, scale.
- Cell 11: polynomial, kind polynomial, fields P, values, coefficients.
- Cell 13: characteristic, kind characteristic, fields A.
- Cell 15: reduction, kind reduction, fields A, power.
- Cell 17: inverse_polynomial, kind inverse_polynomial, fields A.
- Cell 19: trace_product, kind trace_product, fields X, Y.
- Cell 21: multiplicity_a, kind multiplicity, fields n, values, geometric, diagonalizable.
- Cell 23: multiplicity_b, kind multiplicity, fields n, values, geometric, diagonalizable.
- Cell 25: simultaneous, kind simultaneous, fields P, alpha, beta.
- Cell 27: repeated_common, kind repeated_common, fields P, repeat_value, other_value, block, other_beta.
- Cell 29: commuting, kind commuting, fields A, B.
- Cell 31: noncommuting, kind commuting, fields A, B.
- Cell 33: restriction, kind restriction, fields A, W, coordinates, steps.
- Cell 35: noninvariant, kind restriction, fields A, W, coordinates, steps.
- Cell 37: eigenspace, kind eigenspace, fields A, eigenvalue.
- Cell 39: orbit, kind orbit, fields A, x, steps.
- Cell 41: projectors, kind projectors, fields P, values, x.
- Cell 43: basis_freedom, kind basis_freedom, fields P, values, H.
- Cell 45: invariant_pair, kind invariant_pair, fields A, W1, W2.
- Cell 47: diagonalizability, kind diagonalizability, fields A.

The first control also displays the actual POWER result; restriction shows geometry and the restriction matrix; projectors shows operators and selected vector components. Use packet truth for conditional invariant/common-basis cases. New eigenspace candidates may produce 0-column matrices. All 31 main figures saved; independent numerical review should reuse saved data rather than rerun main.

## Final author delivery

- Assembled lesson: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-lesson.json; 74 sections, 36 fully worked questions, 24 MC, 41 figures.
- Full question numerics: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-author-practice-exact.json; exact strings in checks[].values with shape, boolean facts use value. 90 groups / 308 values; published_programs includes the literal HTML-extracted source and actual stdout.
- Final author QA: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-author-qa.json; 93 final native images: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-author-native-review.json.
- Final KaTeX: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-author-katex.json, 993 formulas, zero errors/warnings.
- Handoff: sources/notes/20261117-seventyninth-la-exercise-5-2-5-3-ch5-2021-handoff.json.
- invariant_pair renderer now has a general subspace title and the four true/false invariance results. The main and both notebook outputs were refreshed from saved packets only. Original process cdefed7f95ea4031a21d59c418cfc9b6 exited 0.
- Core and numeric packets remain the existing completed results.
