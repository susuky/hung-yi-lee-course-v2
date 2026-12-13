"""Figures generated from the exact saved calculation packets."""
from pathlib import Path
import json
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
from orthogonal_eigen_review2022 import exact_matrix, numeric_matrix

FONT = next((p for p in [Path('C:/Windows/Fonts/msjh.ttc'),
                        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
             if p.exists()), None)
if FONT:
    plt.rcParams['font.family'] = [FontProperties(fname=str(FONT)).get_name(), 'DejaVu Sans']
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12,
                     'axes.unicode_minus': False, 'mathtext.fontset': 'stix',
                     'figure.facecolor': '#f8fafc', 'axes.facecolor': 'white',
                     'savefig.facecolor': '#f8fafc'})
COLORS = ['#2369bd', '#d97816', '#237c5e', '#bb414d', '#7756a6']

def _math(value):
    return '$' + sp.latex(sp.sympify(value)) + '$'

def _finish(fig, title, footer=None):
    fig.suptitle(title, fontsize=18, fontweight='bold', y=.98)
    if footer:
        fig.text(.5, .015, footer, ha='center', va='bottom', fontsize=11)
    fig.tight_layout(rect=(.01, .055 if footer else .015, .99, .92), pad=2.2)
    return fig

def _table(ax, matrix, title, headers=None):
    matrix = sp.Matrix(matrix)
    ax.axis('off')
    ax.set_title(title, pad=15)
    rows = [[_math(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]
    table = ax.table(cellText=rows, colLabels=headers, cellLoc='center',
                     bbox=[.07, .11, .86, .70])
    table.auto_set_font_size(False)
    table.set_fontsize(15 if max(matrix.shape) <= 3 else 12)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor('#d5dfeb')
        if headers and i == 0:
            cell.set_facecolor(COLORS[0])
            cell.set_text_props(color='white')
        else:
            cell.set_facecolor('#edf3fb' if i % 2 == 0 else 'white')
    return table

def _arrows(ax, matrix, labels, title, limits=None, axis_labels=('第1分量', '第2分量')):
    matrix = np.asarray(matrix, dtype=float)
    assert matrix.shape[0] == 2
    ax.set_title(title, pad=15)
    ax.axhline(0, color='#a2b1c1', lw=1)
    ax.axvline(0, color='#a2b1c1', lw=1)
    ax.grid(alpha=.18)
    handles, used = [], set()
    for i in range(matrix.shape[1]):
        if i in used:
            continue
        same = [j for j in range(i, matrix.shape[1])
                if np.allclose(matrix[:, j], matrix[:, i], atol=1e-12)]
        used.update(same)
        vector = matrix[:, i]
        label = ' = '.join(labels[j] for j in same)
        color = COLORS[i % len(COLORS)]
        if np.linalg.norm(vector) > 1e-12:
            ax.annotate('', xy=vector, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', color=color, lw=2.7, mutation_scale=17))
        else:
            ax.scatter([0], [0], color=color, s=44, zorder=5)
            label += ' = 0'
        handles.append(Line2D([0], [0], color=color, lw=2.7, label=label))
    bound = limits or 1.35 * max(1, float(np.max(np.abs(matrix))))
    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_aspect('equal')
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.26), ncol=2, frameon=False, fontsize=10)
    return handles

def pair_plot(packet):
    assert numeric_matrix(packet, 'Q').shape == (2, 2)
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 9))
    B = numeric_matrix(packet, 'ordered_B')
    Q = numeric_matrix(packet, 'Q')
    AQ = numeric_matrix(packet, 'AQ')
    ordered = [sp.sympify(x) for x in packet['ordered_eigenvalues']]
    common_bound = 1.35 * max(1, float(np.max(np.abs(B))), float(np.max(np.abs(Q))))
    _arrows(axes[0, 0], B, ['第1個輸入', '第2個輸入'],
            '輸入的兩個特徵方向', common_bound)
    _table(axes[0, 1], exact_matrix(packet, 'T'), '正交座標中的矩陣 QᵀAQ')
    _arrows(axes[1, 0], Q, ['q₁', 'q₂'], '正交化並單位化後', common_bound)
    base = float(ordered[1]) * Q[:, 1]
    end = AQ[:, 1]
    vectors = np.column_stack([base, end])
    labels = ['d₂q₂，d₂=' + str(ordered[1]), 'Aq₂']
    handles = _arrows(axes[1, 1], vectors, labels, '第二個新方向的實際作用')
    difference = end - base
    if np.linalg.norm(difference) > 1e-12:
        axes[1, 1].annotate('', xy=end, xytext=base,
                           arrowprops=dict(arrowstyle='-|>', color=COLORS[3], lw=2.5,
                                           linestyle='--', mutation_scale=17))
        handles.append(Line2D([0], [0], color=COLORS[3], lw=2.5, linestyle='--', label='殘差 r₂'))
        axes[1, 1].legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.26), ncol=2, frameon=False, fontsize=10)
    result = '兩個新方向都保留特徵向量性質' if packet['checks']['all_eigenvectors_preserved'] else '第二個新方向留下非零殘差'
    squared = exact_matrix(packet, 'residual_norm_squared')
    return _finish(fig, result,
                   '對角倍率 (' + ', '.join(str(v) for v in ordered) + ')；'
                   '殘差長度平方 (' + ', '.join(str(v) for v in squared) + ')')

def same_space_plot(packet):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.8))
    plane = np.array([[1 / np.sqrt(2), 0], [1 / np.sqrt(2), 0], [0, 1]], dtype=float)
    B = numeric_matrix(packet, 'ordered_B')
    Q = numeric_matrix(packet, 'Q')
    before = plane.T @ B[:, :2]
    after = plane.T @ Q[:, :2]
    bound = 1.35 * max(1, float(np.max(np.abs(before))), float(np.max(np.abs(after))))
    labels = ('沿 (1,1,0)/√2', '沿 e₃')
    _arrows(axes[0, 0], before, ['u₁', 'u₂'], '同一平面內的原始方向', bound, labels)
    _arrows(axes[0, 1], after, ['q₁', 'q₂'], '在這個平面內扣掉重疊', bound, labels)
    _table(axes[1, 0], exact_matrix(packet, 'A'), '實對稱矩陣 A')
    _table(axes[1, 1], exact_matrix(packet, 'T'), 'QᵀAQ 的非對角位置全為零')
    values = packet['ordered_eigenvalues']
    return _finish(fig, '同一特徵空間內正交化：方向改變，倍率保持',
                   '平面內的倍率為 ' + values[0] + '；第三個垂直方向的倍率為 ' + values[2])

def triangular_plot(packet):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    fields = [('ordered_B', '依輸入順序排好的 B'), ('Q', '單位正交基底 Q'),
              ('R', 'B = QR 的上三角 R'), ('ordered_D', '原本的對角倍率 D'),
              ('A', '標準座標中的 A'), ('T', 'QᵀAQ = RDR⁻¹')]
    for ax, (key, title) in zip(axes.flat, fields):
        _table(ax, exact_matrix(packet, key), title)
    values = list(exact_matrix(packet, 'residual_norm_squared'))
    return _finish(fig, '正交化特徵基底，得到上三角表示',
                   '各欄的特徵殘差長度平方：' + ', '.join(str(v) for v in values))

def sweep_plot(packet):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4))
    shears = numeric_matrix(packet, 'shears').ravel()
    squares = numeric_matrix(packet, 'residual_norm_squared').ravel()
    gap = float(sp.sympify(packet['parameters']['gap']))
    lo, hi = float(min(shears)), float(max(shears))
    span = max(1, hi - lo)
    xx = np.linspace(lo - .12 * span, hi + .12 * span, 250)
    axes[0].plot(xx, (xx * gap) ** 2, color=COLORS[0], lw=2)
    axes[0].scatter(shears, squares, color=COLORS[1], s=55, zorder=4, label='本次輸入')
    axes[0].set_xlabel('u₂=(s,1) 的第一分量 s')
    axes[0].set_ylabel('特徵殘差的長度平方')
    axes[0].set_title('q₂=e₂，殘差為 s(λ₂−λ₁)e₁', pad=15)
    axes[0].grid(alpha=.2)
    axes[0].legend()
    rows = sp.Matrix([[s, sp.sympify(packet['parameters']['gap']) * s, square]
                      for s, square in zip(exact_matrix(packet, 'shears'),
                                           exact_matrix(packet, 'residual_norm_squared'))])
    _table(axes[1], rows, '逐一代回 Aq₂−λ₂q₂', ['s', '第一分量', '長度平方'])
    return _finish(fig, '第一分量與倍率差一起決定殘差',
                   'λ₁=' + packet['parameters']['lambda1'] + '，λ₂−λ₁=' + packet['parameters']['gap'])

def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125, bbox_inches='tight')
    plt.close(fig)
    with Image.open(path) as im:
        return dict(path=path.as_posix(), width=im.width, height=im.height)

if __name__ == '__main__':
    data = json.loads(Path('experiments/output/orthogonal-eigen-review2022/main/calculations.json').read_text('utf-8'))
    packets = {packet['name']: packet for packet in data['packets']}
    out = Path('assets/diagrams/orthogonal-eigen-review2022')
    specifications = [
        ('source_pair', pair_plot, '01-eigenbasis-after-gs.png', 'r2022-eigen-gs-result',
         '兩個原特徵方向經正交化變成座標軸；Aq₂=(1,2)，比2q₂多出e₁。',
         '四格圖對照原特徵方向、單位正交基底、上三角表示與第二方向的非零殘差。'),
        ('reverse_pair', pair_plot, '02-reverse-order.png', 'r2022-eigen-reverse-order',
         '先取(1,1)時，第一個新方向保留倍率2；第二個方向的殘差長度平方為1。',
         '把兩個特徵向量倒序正交化後，Q轉了方向，表示矩陣為二階上三角，對角線為2與1。'),
        ('symmetric_repeated', same_space_plot, '03-same-eigenspace.png', 'r2022-eigen-symmetric-example',
         '前兩個方向都屬於倍率3的平面，正交化後仍保留倍率3；垂直方向的倍率為1。',
         '在同一特徵平面內正交化的前後方向，以及原對稱矩陣和正交座標下的對角矩陣。'),
        ('triangular_three', triangular_plot, '04-qr-triangular.png', 'r2022-eigen-triangular',
         '三階例的Q是單位矩陣，R就是B；RDR⁻¹算出上三角A，非對角項記錄方向間的混合。',
         '六個矩陣表逐一列出特徵基底B、正交Q、上三角R、D、A及Q轉置乘A乘Q。'),
        ('source_sweep', sweep_plot, '05-eigen-residual.png', 'r2022-eigen-residual-measure',
         '固定倍率差為1時，殘差長度平方等於s²；第一分量為0時，原本兩個特徵方向已正交。',
         '殘差長度平方隨第一分量s形成拋物線，旁邊列出五個第一分量的完整數值。')]
    manifest = []
    for name, draw, filename, section_id, caption, alt in specifications:
        record = save_figure(draw(packets[name]), out / filename)
        record.update(key='r2022-orthogonal-' + name, kind='computed_figure', packet=name,
                      section_id=section_id, caption=caption, alt=alt)
        manifest.append(record)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(dict(status='passed', figures=len(manifest),
                          paths=[record['path'] for record in manifest]), ensure_ascii=False))
