"""2021 線性系統與線性組合：原片算例及明確標示的補充跟做。"""

# %% 工具：精確分數與矩陣乘向量
from fractions import Fraction as F

def mv(A, x):
    return [sum(F(a) * F(b) for a, b in zip(row, x)) for row in A]

def combination(vectors, coefficients):
    return [
        sum(F(c) * F(v[i]) for c, v in zip(coefficients, vectors))
        for i in range(len(vectors[0]))
    ]

def show(values):
    return [str(v) for v in values]

results = {}


# %% 原片：同一乘法的 row 與 column 算法
A = [[1, 2, 3], [4, 5, 6]]
x = [1, 2, 3]
columns = [[1, 4], [2, 5], [3, 6]]
results["row_product"] = show(mv(A, x))
results["column_product"] = show(combination(columns, x))
print("Row:", results["row_product"])
print("Column:", results["column_product"])

A2 = [[1, 4], [-3, 2]]
x2 = [-2, F(1, 2)]
results["signed_product"] = show(mv(A2, x2))
results["signed_contributions"] = [
    show([x2[0] * F(a) for a in [1, -3]]),
    show([x2[1] * F(a) for a in [4, 2]]),
]
print("Signed contributions:", results["signed_contributions"])
print("Signed output:", results["signed_product"])


# %% 原片與跟做：形狀、單位向量、線性規則
x = [1, -1]
results["shape_examples"] = {
    "three_outputs": show(mv([[1, -1], [2, 3], [1, 4]], x)),
    "four_outputs": show(mv([[2, 1], [3, 2], [0, -1], [1, -3]], x)),
}
e1, e2 = [1, 0], [0, 1]
results["recover_columns"] = [show(mv(A2, e1)), show(mv(A2, e2))]
u, v = [1, 0], [0, 2]
results["linearity"] = {
    "Au": show(mv(A2, u)),
    "Av": show(mv(A2, v)),
    "A_u_plus_v": show(mv(A2, [u[i] + v[i] for i in range(2)])),
    "A_minus_2u": show(mv(A2, [-2 * item for item in u])),
}
print("Shapes:", results["shape_examples"])
print("Recovered columns:", results["recover_columns"])
print("Linearity:", results["linearity"])

identity = [[1, 0], [0, 1]]
other = [[1, 0], [0, 2]]
results["black_box_probes"] = {
    "e1": [show(mv(identity, e1)), show(mv(other, e1))],
    "e2": [show(mv(identity, e2)), show(mv(other, e2))],
}
print("Black boxes:", results["black_box_probes"])


# %% 原片：三個向量的線性組合
results["three_vector_combination"] = show(
    combination([[1, 1], [1, 3], [1, -1]], [-3, 4, 1])
)
print("Combination:", results["three_vector_combination"])


# %% 原片例一：兩條方程式要求同一左式等於 1 與 2
A_no = [[3, 6], [2, 4]]
b_no = [3, 4]
results["no_solution"] = {
    "left_expression": "x1 + 2*x2",
    "required_by_equation_1": str(F(b_no[0], 3)),
    "required_by_equation_2": str(F(b_no[1], 2)),
    "reachable_target": show(mv(A_no, [1, 0])),
    "same_target_another_input": show(mv(A_no, [-1, 1])),
}
print("No-solution contradiction:", results["no_solution"])


# %% 原片例二與跟做：唯一解、任意目標的通式
A_unique = [[2, 3], [3, 1]]
results["unique_solution"] = {
    "x": ["-1", "2"],
    "Ax": show(mv(A_unique, [-1, 2])),
}

def solve_example_two(b1, b2):
    return [F(3 * b2 - b1, 7), F(3 * b1 - 2 * b2, 7)]

x_new = solve_example_two(1, 0)
results["new_target"] = {
    "target": ["1", "0"],
    "x": show(x_new),
    "Ax": show(mv(A_unique, x_new)),
}
print("Original target:", results["unique_solution"])
print("New target:", results["new_target"])


# %% 原片例三與補充推導：一組解加上零空間方向
A_many = [[2, 6], [1, 3]]
z = [-3, 1]
results["null_direction"] = {"z": show(z), "Az": show(mv(A_many, z))}
results["solution_family"] = []
for t in [-2, -1, 0, 1, 2]:
    x = [-2 - 3 * t, t]
    row = {"t": t, "x": show(x), "Ax": show(mv(A_many, x))}
    results["solution_family"].append(row)
print("Null direction:", results["null_direction"])
for row in results["solution_family"]:
    print(row)


# %% 補成座標的三維反例：第三個座標始終為零
vectors = [[1, 0, 0], [0, 1, 0], [1, 1, 0]]
coefficients = [-2, 3, 4]
results["coplanar_example"] = {
    "coefficients": coefficients,
    "output": show(combination(vectors, coefficients)),
    "target_outside_plane": [0, 0, 1],
}
independent_vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
results["independent_example"] = show(
    combination(independent_vectors, [2, 3, 4])
)
print("Coplanar:", results["coplanar_example"])
print("Independent directions:", results["independent_example"])


# %% 自己改數字：用精確分數核對任意目標
# 改這兩個整數，重新觀察例二的解。
target = [5, -2]
solution = solve_example_two(*target)
print("Your target:", target)
print("Your coefficients:", show(solution))
print("Multiply back:", show(mv(A_unique, solution)))

if __name__ == "__main__":
    import json
    from pathlib import Path
    output_path = Path(__file__).with_name("linear-combination-systems-2021-results.json")
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
