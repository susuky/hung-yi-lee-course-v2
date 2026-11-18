# 正交與對稱矩陣原課：獨立計算

## p4_p5_norm_examples

```json
{
  "rotation": [
    [
      "cos(theta)",
      "-sin(theta)"
    ],
    [
      "sin(theta)",
      "cos(theta)"
    ]
  ],
  "reflection": [
    [
      "1",
      "0"
    ],
    [
      "0",
      "-1"
    ]
  ],
  "projection": [
    [
      "1",
      "0"
    ],
    [
      "0",
      "0"
    ]
  ],
  "derived_input": [
    [
      "3"
    ],
    [
      "4"
    ]
  ],
  "reflection_output": [
    [
      "3"
    ],
    [
      "-4"
    ]
  ],
  "projection_output": [
    [
      "3"
    ],
    [
      "0"
    ]
  ],
  "derived_quarter_turn": [
    [
      "0",
      "-1"
    ],
    [
      "1",
      "0"
    ]
  ],
  "quarter_turn_eigenvalues": [
    "I",
    "-I"
  ]
}
```

## p9_p11_orthogonal_operators

```json
{
  "p9_matrix": [
    [
      "sqrt(2)/2",
      "0",
      "sqrt(2)/2"
    ],
    [
      "sqrt(2)/2",
      "0",
      "-sqrt(2)/2"
    ],
    [
      "0",
      "1",
      "0"
    ]
  ],
  "p9_determinant": "1",
  "p11_inverse": [
    [
      "sqrt(2)/2",
      "sqrt(2)/2",
      "0"
    ],
    [
      "0",
      "0",
      "1"
    ],
    [
      "-sqrt(2)/2",
      "sqrt(2)/2",
      "0"
    ]
  ],
  "p11_matrix": [
    [
      "sqrt(2)/2",
      "0",
      "-sqrt(2)/2"
    ],
    [
      "sqrt(2)/2",
      "0",
      "sqrt(2)/2"
    ],
    [
      "0",
      "1",
      "0"
    ]
  ],
  "p11_determinant": "-1",
  "p11_input": [
    [
      "sqrt(2)/2"
    ],
    [
      "0"
    ],
    [
      "sqrt(2)/2"
    ]
  ],
  "p11_output": [
    [
      "0"
    ],
    [
      "1"
    ],
    [
      "0"
    ]
  ],
  "derived_determinant_one_matrix": [
    [
      "2",
      "0"
    ],
    [
      "0",
      "1/2"
    ]
  ],
  "derived_product": [
    [
      "1/2",
      "-sqrt(2)/2",
      "1/2"
    ],
    [
      "1/2",
      "sqrt(2)/2",
      "1/2"
    ],
    [
      "sqrt(2)/2",
      "0",
      "-sqrt(2)/2"
    ]
  ]
}
```

## p14_real_eigenvalues_2x2

```json
{
  "matrix": [
    [
      "a",
      "b"
    ],
    [
      "b",
      "c"
    ]
  ],
  "monic_characteristic_polynomial": "a*c - a*t - b**2 - c*t + t**2",
  "discriminant": "a**2 - 2*a*c + 4*b**2 + c**2",
  "eigenvalues": [
    "a/2 + c/2 + sqrt(4*b**2 + (a - c)**2)/2",
    "a/2 + c/2 - sqrt(4*b**2 + (a - c)**2)/2"
  ]
}
```

## p18_2x2_symmetric

```json
{
  "matrix": [
    [
      "2",
      "-2"
    ],
    [
      "-2",
      "5"
    ]
  ],
  "orthogonal_basis": [
    [
      "-sqrt(5)/5",
      "2*sqrt(5)/5"
    ],
    [
      "2*sqrt(5)/5",
      "sqrt(5)/5"
    ]
  ],
  "diagonal": [
    [
      "6",
      "0"
    ],
    [
      "0",
      "1"
    ]
  ],
  "derived_input": [
    [
      "3"
    ],
    [
      "4"
    ]
  ],
  "derived_coordinates": [
    [
      "sqrt(5)"
    ],
    [
      "2*sqrt(5)"
    ]
  ],
  "derived_output": [
    [
      "-2"
    ],
    [
      "14"
    ]
  ]
}
```

## p19_3x3_repeated_eigenvalue

```json
{
  "matrix": [
    [
      "4",
      "2",
      "2"
    ],
    [
      "2",
      "4",
      "2"
    ],
    [
      "2",
      "2",
      "4"
    ]
  ],
  "original_eigenspace_basis": [
    [
      "-1",
      "-1"
    ],
    [
      "1",
      "0"
    ],
    [
      "0",
      "1"
    ]
  ],
  "gram_schmidt_coefficient": "1/2",
  "gram_schmidt_residual": [
    [
      "-1/2"
    ],
    [
      "-1/2"
    ],
    [
      "1"
    ]
  ],
  "orthogonal_basis": [
    [
      "-sqrt(2)/2",
      "sqrt(6)/6",
      "sqrt(3)/3"
    ],
    [
      "sqrt(2)/2",
      "sqrt(6)/6",
      "sqrt(3)/3"
    ],
    [
      "0",
      "-sqrt(6)/3",
      "sqrt(3)/3"
    ]
  ],
  "diagonal": [
    [
      "2",
      "0",
      "0"
    ],
    [
      "0",
      "2",
      "0"
    ],
    [
      "0",
      "0",
      "8"
    ]
  ],
  "eigenvalue_2_projector": [
    [
      "2/3",
      "-1/3",
      "-1/3"
    ],
    [
      "-1/3",
      "2/3",
      "-1/3"
    ],
    [
      "-1/3",
      "-1/3",
      "2/3"
    ]
  ],
  "eigenvalue_8_projector": [
    [
      "1/3",
      "1/3",
      "1/3"
    ],
    [
      "1/3",
      "1/3",
      "1/3"
    ],
    [
      "1/3",
      "1/3",
      "1/3"
    ]
  ],
  "derived_input": [
    [
      "1"
    ],
    [
      "2"
    ],
    [
      "3"
    ]
  ],
  "derived_output": [
    [
      "14"
    ],
    [
      "16"
    ],
    [
      "18"
    ]
  ]
}
```

## p24_spectral_decomposition

```json
{
  "matrix": [
    [
      "3",
      "-4"
    ],
    [
      "-4",
      "-3"
    ]
  ],
  "orthogonal_basis": [
    [
      "-2*sqrt(5)/5",
      "sqrt(5)/5"
    ],
    [
      "sqrt(5)/5",
      "2*sqrt(5)/5"
    ]
  ],
  "diagonal": [
    [
      "5",
      "0"
    ],
    [
      "0",
      "-5"
    ]
  ],
  "positive_projector": [
    [
      "4/5",
      "-2/5"
    ],
    [
      "-2/5",
      "1/5"
    ]
  ],
  "negative_projector": [
    [
      "1/5",
      "2/5"
    ],
    [
      "2/5",
      "4/5"
    ]
  ]
}
```

## p29_reflection_in_a_line

```json
{
  "line_unit_vector": [
    [
      "cos(theta)"
    ],
    [
      "sin(theta)"
    ]
  ],
  "perpendicular_unit_vector": [
    [
      "-sin(theta)"
    ],
    [
      "cos(theta)"
    ]
  ],
  "basis": [
    [
      "cos(theta)",
      "-sin(theta)"
    ],
    [
      "sin(theta)",
      "cos(theta)"
    ]
  ],
  "reflection_matrix": [
    [
      "cos(2*theta)",
      "sin(2*theta)"
    ],
    [
      "sin(2*theta)",
      "-cos(2*theta)"
    ]
  ]
}
```

## 推導條件

- For a real square linear map, norm preservation implies orthonormal columns by testing e_i and e_i+e_j. Orthonormal columns imply Q^T Q=I; full rank then gives Q^(-1)=Q^T and Q Q^T=I. Inner-product preservation follows by u^T Q^T Qv.
- The p5 condition lambda not equal to plus or minus one refers to a real eigenvalue. A real orthogonal matrix can have complex eigenvalues; all of them have modulus one. A quarter-turn has eigenvalues plus and minus i.
- On p9, det Q is plus or minus one follows from det(Q^T Q)=det(Q)^2=1. For the reverse direction inspect Q^T Q; diag(2,1/2) is a worked comparison with determinant one and unequal squared column lengths.
- The p9 displayed 3D matrix and the p11 constructed operator have different sign arrangements. They are recorded separately; copy each from its own source frame.
- The p11 construction first places v in column two of A^(-1), fills the remaining columns with an orthonormal completion, and then transposes. There are multiple valid completions.
- For a real symmetric A, allow a complex eigenvector z. Since A*=A, z*Az is real, and lambda=(z*Az)/(z*z) is real. A nonzero real eigenvector can then be taken from the real or imaginary part. This supplies the all-dimension proof behind the 2x2 discriminant example.
- Use the monic convention p(t)=det(tI-A). Page 15 labels det(A-tI) but writes a product of (t-lambda); the missing global sign is (-1)^n.
- If Au=lambda u and Av=mu v with distinct real eigenvalues, lambda u^T v=(Au)^T v=u^T Av=mu u^T v. Hence u^T v=0. Inside one repeated eigenspace choose an orthonormal basis with Gram-Schmidt.
- The real spectral theorem says there exists a complete orthonormal eigenbasis. For p19 the two initially chosen eigenvectors for lambda=2 have inner product one; the second source unit vector is the negative of the direct Gram-Schmidt residual after normalization.
- The appendix induction first normalizes b1, extends it to an orthonormal basis B, and obtains B^T A B=diag(lambda,S) using symmetry. S is real symmetric. If C^T S C=L by induction, then B diag(1,C) orthogonally diagonalizes A.
- Page 20 PDF export drops the procedure at the bottom and page 23 drops two projector-action equations. Use PPT text and original video frames for the complete steps.
- For unit eigenvectors u_i, E_i=u_i u_i^T is symmetric rank one and idempotent. E_i E_j=0 for i not equal to j; sum_i E_i=I, and A=sum_i lambda_i E_i.
- Within a repeated eigenspace the individual rank-one projectors depend on the chosen basis, while their sum is the unique projector onto that eigenspace.
- For reflection about a line through the origin with unit direction b, H=2bb^T-I. The along-line eigenvalue is one, the perpendicular eigenvalue is minus one.
- The extra numeric input vectors, quarter-turn and determinant-one comparison are explicitly derived lesson examples. Original source matrices and vectors are separately named in the cases.
