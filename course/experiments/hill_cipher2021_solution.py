"""2021 Linear Algebra HW2: complete two-function solution and the original file format."""
from pathlib import Path
import sys
import numpy as np
import sympy as sp

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"

def string_to_matrix(text):
    values = [ALPHABET.index(c) for c in text]
    return np.array(values, dtype=np.int64).reshape(-1, 3).T

def matrix_to_string(matrix):
    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())

def mod_inv(key):
    A = sp.Matrix(key)
    determinant = int(A.det())
    factor = pow(determinant, -1, 31)
    B = (factor * A.adjugate()).applyfunc(lambda x: int(x) % 31)
    return np.array(B.tolist(), dtype=np.int64)

def decode(cipher, key):
    A = np.array([int(v) for v in key.split()], dtype=np.int64)
    A = A.reshape(3, 3)
    C = string_to_matrix(cipher)
    P = mod_inv(A) @ C % 31
    return matrix_to_string(P)

def get_key(cipher, plain):
    P = string_to_matrix(plain)
    C = string_to_matrix(cipher)
    A = C @ mod_inv(P) % 31
    return " ".join(str(int(v)) for v in A.ravel())

def solve(student_id, input_text):
    lines = input_text.splitlines()
    p1_cipher, p1_key = lines[:2]
    p2_cipher1, p2_plain1, p2_cipher2 = lines[3:]
    p2_key = get_key(p2_cipher1, p2_plain1)
    return "\n".join([
        student_id,
        decode(p1_cipher, p1_key),
        p2_key,
        decode(p2_cipher2, p2_key),
    ])

if __name__ == "__main__":
    student_id = sys.argv[1]
    text = Path(student_id + ".txt").read_text(encoding="utf-8")
    answer = solve(student_id, text)
    Path(student_id + "_ans.txt").write_text(answer, encoding="utf-8")
