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

def get_key(cipher, plain):
    P = string_to_matrix(plain)
    C = string_to_matrix(cipher)
    A = C @ mod_inv(P) % 31
    return " ".join(str(int(v)) for v in A.ravel())
