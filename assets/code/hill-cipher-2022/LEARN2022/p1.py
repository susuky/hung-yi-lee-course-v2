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
