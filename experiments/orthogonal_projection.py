"""重算正交投影與最小平方講義中的例子。
執行：python experiments/orthogonal_projection.py
需要 NumPy。結果寫入 experiments/output/orthogonal-projection.json。
"""
import json
from pathlib import Path

import numpy as np


def solve_projection(C, v):
    """C 每一欄是一個可用方向；回傳係數、最近向量與殘差。"""
    C = np.asarray(C, dtype=float)
    v = np.asarray(v, dtype=float)
    coefficients, _, rank, singular_values = np.linalg.lstsq(C, v, rcond=None)
    projected = C @ coefficients
    residual = v - projected
    np.testing.assert_allclose(C.T @ residual, 0, atol=1e-10)
    return {
        "coefficients": coefficients.tolist(),
        "projected": projected.tolist(),
        "residual": residual.tolist(),
        "squared_error": float(residual @ residual),
        "distance": float(np.linalg.norm(residual)),
        "rank": int(rank),
        "singular_values": singular_values.tolist(),
    }


def main():
    # 投到 span([2,1])：係數9/5、投影(18/5,9/5)。
    line = solve_projection([[2], [1]], [4, 1])
    np.testing.assert_allclose(line["projected"], [18 / 5, 9 / 5])
    np.testing.assert_allclose(line["residual"], [2 / 5, -4 / 5])
    assert np.isclose(line["squared_error"], 4 / 5)

    # 同一直線換成方向向量(4,2)，投影不變、係數減半。
    rescaled = solve_projection([[4], [2]], [4, 1])
    np.testing.assert_allclose(rescaled["projected"], line["projected"])
    assert np.isclose(rescaled["coefficients"][0], 9 / 10)

    C = np.array([[1., -2.], [1., 0.], [0., 1.]])
    plane = solve_projection(C, [1, 3, 4])
    np.testing.assert_allclose(plane["coefficients"], [4, 2])
    np.testing.assert_allclose(plane["projected"], [0, 4, 2], atol=1e-12)
    np.testing.assert_allclose(plane["residual"], [1, -1, 2])
    n = np.array([1., -1., 2.])
    P = np.eye(3) - np.outer(n, n) / (n @ n)
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    np.testing.assert_allclose(P.T, P)
    np.testing.assert_allclose(P @ np.array([1., 3., 4.]), [0, 4, 2], atol=1e-12)
    # 沿平面移往另一點：距離平方增加量等於平面內的位移平方。
    w = np.array(plane["projected"])
    v = np.array([1., 3., 4.])
    for coefficients in ([1, 0], [-2, 1], [.3, -.7]):
        displacement = C @ coefficients
        np.testing.assert_allclose(
            np.linalg.norm(v - w - displacement) ** 2,
            plane["squared_error"] + np.linalg.norm(displacement) ** 2,
        )

    x = np.array([0., 1., 2.])
    y = np.array([1., 2., 2.])
    regression = solve_projection(np.column_stack([np.ones_like(x), x]), y)
    np.testing.assert_allclose(regression["coefficients"], [7 / 6, 1 / 2])
    np.testing.assert_allclose(regression["projected"], [7 / 6, 5 / 3, 13 / 6])
    assert np.isclose(regression["squared_error"], 1 / 6)

    rough = np.array([2.60, 2.72, 2.75, 2.67, 2.68])
    finished = np.array([2.00, 2.10, 2.10, 2.03, 2.04])
    parts = solve_projection(np.column_stack([np.ones_like(rough), rough]), finished)
    parts["prediction_at_2_65"] = float(np.array([1., 2.65]) @ parts["coefficients"])

    qx = np.array([0., 1., 2., 3., 3.5])
    qy = np.array([100., 118., 92., 48., 7.])
    quadratic = solve_projection(np.column_stack([np.ones_like(qx), qx, qx ** 2]), qy)

    # 欄向量相依時，係數可能有多組；lstsq 回傳長度最小的一組。
    deficient = solve_projection([[1, 2], [1, 2]], [1, 3])
    np.testing.assert_allclose(deficient["coefficients"], [.4, .8])
    np.testing.assert_allclose(deficient["projected"], [2, 2])
    assert deficient["rank"] == 1
    for coefficients in ([2, 0], [0, 1], [.4, .8]):
        np.testing.assert_allclose(np.array([[1, 2], [1, 2]]) @ coefficients, [2, 2])

    # x 只有0、1時，x²=x，二次模型的設計矩陣只有rank 2。
    binary_x = np.array([0., 1., 0., 1.])
    binary_C = np.column_stack([np.ones_like(binary_x), binary_x, binary_x ** 2])
    binary_quadratic = solve_projection(binary_C, [1, 3, 2, 4])
    assert binary_quadratic["rank"] == 2
    np.testing.assert_allclose(binary_quadratic["coefficients"], [1.5, 1., 1.])
    np.testing.assert_allclose(binary_quadratic["projected"], [1.5, 3.5, 1.5, 3.5])

    result = {
        "line": line, "rescaled_basis": rescaled, "plane": plane,
        "plane_projection_matrix": P.tolist(), "three_point_regression": regression,
        "original_parts_example": parts, "original_quadratic_example": quadratic,
        "rank_deficient": deficient, "binary_quadratic": binary_quadratic, "checks": "passed",
    }
    output = Path("experiments/output/orthogonal-projection.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
