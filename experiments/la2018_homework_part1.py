"""2018 Linear Algebra HW1/HW2 examples, with editable graph and packing controls."""
from itertools import combinations
from pathlib import Path
import numpy as np
import sympy as sp

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"
ORIGINAL_INPUT = """ENFFISWLX_EYIJR
15 20 13 27 9 20 17 18 25

VRJO_PBB?OXOYSQ
YOU_HAD_TO_LIE_
EEE.FJAZUOQ??ZC"""

def string_matrix(text, packing="row"):
    values = np.array([ALPHABET.index(c) for c in text], dtype=np.int64)
    if len(values) % 3:
        raise ValueError("請先把字串補成三的倍數。")
    if packing == "row":
        return values.reshape(3, -1)
    if packing == "column":
        return values.reshape(-1, 3).T
    raise ValueError("packing 請用 row 或 column。")

def matrix_string(matrix, packing="row"):
    matrix = np.asarray(matrix)
    values = matrix.ravel() if packing == "row" else matrix.T.ravel()
    return "".join(ALPHABET[int(v) % 31] for v in values)

def inverse31(matrix):
    A = sp.Matrix(np.asarray(matrix).tolist())
    return np.array(A.inv_mod(31).tolist(), dtype=np.int64)

def encrypt(text, key, packing="row"):
    P = string_matrix(text, packing)
    C = np.asarray(key, dtype=np.int64) @ P % 31
    return matrix_string(C, packing), P, C

def decode(cipher, key, packing="row"):
    K = np.array([int(v) for v in key.split()], dtype=np.int64).reshape(3, 3) if isinstance(key, str) else np.asarray(key, dtype=np.int64)
    P = inverse31(K) @ string_matrix(cipher, packing) % 31
    return matrix_string(P, packing)

def recover_from_matrices(P, C):
    P = np.asarray(P, dtype=np.int64)
    C = np.asarray(C, dtype=np.int64)
    for indices in combinations(range(P.shape[1]), 3):
        columns = list(indices)
        small = P[:, columns]
        if int(sp.Matrix(small.tolist()).det()) % 31:
            K = C[:, columns] @ inverse31(small) % 31
            if not np.array_equal(K @ P % 31, C % 31):
                raise ValueError("其餘明密文和這把鑰匙不一致。")
            return K, columns
    raise ValueError("明文缺少三個獨立方向，請再加入不同的已知配對。")

def get_key(cipher, plain, packing="row"):
    K, columns = recover_from_matrices(string_matrix(plain, packing), string_matrix(cipher, packing))
    return " ".join(str(int(v)) for v in K.ravel()), columns

def solve_hill_input(input_text, student_id="DEMO2018"):
    lines = input_text.splitlines()
    cipher1, key1 = lines[:2]
    known_cipher, known_plain, target = lines[3:6]
    key2, columns = get_key(known_cipher, known_plain)
    answer = "\n".join([student_id, decode(cipher1, key1), key2, decode(target, key2)])
    return answer, columns

def graph_matrices(n, edges):
    B = np.zeros((len(edges), n), dtype=np.int64)
    A = np.zeros((n, n), dtype=np.int64)
    for row, (u, v) in enumerate(edges):
        B[row, u] -= 1
        B[row, v] += 1
        A[u, v] += 1
    return B, A

def p1_has_cycle(sets):
    rows = [row.copy() for row in np.asarray(sets, dtype=np.int64)]
    if any(not row.any() for row in rows):
        return True
    while len(rows) > 1:
        first = rows[0]
        target = int(np.flatnonzero(first == 1)[0])
        added = [first + row for row in rows[1:] if row[target] == -1]
        if any(not row.any() for row in added):
            return True
        rows = rows[1:] + added
    return False

def p2_has_cycle(sets):
    A = np.asarray(sets, dtype=bool)
    P = A.copy()
    for step in range(1, len(A) + 1):
        if np.any(np.diag(P)):
            return True
        P = P @ A
    return False

if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        input_path, student_id = Path(sys.argv[1]), sys.argv[2]
        answer, columns = solve_hill_input(input_path.read_text(encoding="utf-8"), student_id)
        target = input_path.parent / (student_id + "_ans.txt")
        target.write_text(answer, encoding="utf-8")
        print(answer)
        print("答案檔：", target)
    else:
        answer, columns = solve_hill_input(ORIGINAL_INPUT)
        print(answer)
