# 正交基底原課：獨立計算

## p7_source_and_derived_partial_projection

```json
{
  "basis": [
    [
      "1",
      "1",
      "5"
    ],
    [
      "2",
      "1",
      "-4"
    ],
    [
      "3",
      "-1",
      "1"
    ]
  ],
  "gram": [
    [
      "14",
      "0",
      "0"
    ],
    [
      "0",
      "3",
      "0"
    ],
    [
      "0",
      "0",
      "42"
    ]
  ],
  "input": [
    [
      "3"
    ],
    [
      "2"
    ],
    [
      "1"
    ]
  ],
  "coefficients": [
    [
      "5/7"
    ],
    [
      "4/3"
    ],
    [
      "4/21"
    ]
  ],
  "partial_basis": [
    [
      "1",
      "1"
    ],
    [
      "2",
      "1"
    ],
    [
      "3",
      "-1"
    ]
  ],
  "partial_projection": [
    [
      "43/21"
    ],
    [
      "58/21"
    ],
    [
      "17/21"
    ]
  ],
  "partial_projector": [
    [
      "17/42",
      "10/21",
      "-5/42"
    ],
    [
      "10/21",
      "13/21",
      "2/21"
    ],
    [
      "-5/42",
      "2/21",
      "41/42"
    ]
  ],
  "partial_residual": [
    [
      "20/21"
    ],
    [
      "-16/21"
    ],
    [
      "4/21"
    ]
  ]
}
```

## p14_source_gram_schmidt

```json
{
  "original_basis": [
    [
      "1",
      "2",
      "1"
    ],
    [
      "1",
      "1",
      "1"
    ],
    [
      "1",
      "0",
      "2"
    ],
    [
      "1",
      "1",
      "1"
    ]
  ],
  "source_coefficients": [
    "1",
    "5/4",
    "-1/2"
  ],
  "orthogonal_basis": [
    [
      "1",
      "1",
      "1/4"
    ],
    [
      "1",
      "0",
      "-1/4"
    ],
    [
      "1",
      "-1",
      "1/4"
    ],
    [
      "1",
      "0",
      "-1/4"
    ]
  ],
  "squared_lengths": [
    "4",
    "2",
    "1/4"
  ],
  "scaled_integer_basis": [
    [
      "1",
      "1",
      "1"
    ],
    [
      "1",
      "0",
      "-1"
    ],
    [
      "1",
      "-1",
      "1"
    ],
    [
      "1",
      "0",
      "-1"
    ]
  ],
  "upper_triangular_change": [
    [
      "1",
      "1",
      "5/4"
    ],
    [
      "0",
      "1",
      "-1/2"
    ],
    [
      "0",
      "0",
      "1"
    ]
  ],
  "normalized_basis": [
    [
      "1/2",
      "sqrt(2)/2",
      "1/2"
    ],
    [
      "1/2",
      "0",
      "-1/2"
    ],
    [
      "1/2",
      "-sqrt(2)/2",
      "1/2"
    ],
    [
      "1/2",
      "0",
      "-1/2"
    ]
  ],
  "derived_R": [
    [
      "2",
      "2",
      "5/2"
    ],
    [
      "0",
      "sqrt(2)",
      "-sqrt(2)/2"
    ],
    [
      "0",
      "0",
      "1/2"
    ]
  ],
  "projector": [
    [
      "1",
      "0",
      "0",
      "0"
    ],
    [
      "0",
      "1/2",
      "0",
      "1/2"
    ],
    [
      "0",
      "0",
      "1",
      "0"
    ],
    [
      "0",
      "1/2",
      "0",
      "1/2"
    ]
  ],
  "normal": [
    [
      "0"
    ],
    [
      "1"
    ],
    [
      "0"
    ],
    [
      "-1"
    ]
  ],
  "derived_input": [
    [
      "2"
    ],
    [
      "3"
    ],
    [
      "-1"
    ],
    [
      "5"
    ]
  ],
  "derived_projection": [
    [
      "2"
    ],
    [
      "4"
    ],
    [
      "-1"
    ],
    [
      "4"
    ]
  ],
  "derived_residual": [
    [
      "0"
    ],
    [
      "-1"
    ],
    [
      "0"
    ],
    [
      "1"
    ]
  ],
  "derived_orthogonal_coefficients": [
    [
      "9/4"
    ],
    [
      "3/2"
    ],
    [
      "-7"
    ]
  ],
  "derived_orthonormal_coefficients": [
    [
      "9/2"
    ],
    [
      "3*sqrt(2)/2"
    ],
    [
      "-7/2"
    ]
  ]
}
```

## derived_dependent_input

```json
{
  "third_input": [
    [
      "5"
    ],
    [
      "3"
    ],
    [
      "1"
    ],
    [
      "3"
    ]
  ],
  "input_rank": "2",
  "third_residual": [
    [
      "0"
    ],
    [
      "0"
    ],
    [
      "0"
    ],
    [
      "0"
    ]
  ]
}
```

## 推導條件

- For an orthogonal basis of W, the coefficient formula reconstructs u exactly when u belongs to W. For arbitrary u in R^n, the same coefficients reconstruct its orthogonal projection onto W.
- Use C in R^(n x k), C=[v_1 ... v_k]. The slide page 9 uses n for the last basis-column label despite defining k vectors; keep ambient and basis dimensions consistent.
- For nonzero orthogonal columns, C^T C is diagonal with squared lengths. D=(C^T C)^(-1) has reciprocal squared lengths; P_W=C D C^T. For orthonormal Q, P_W=Q Q^T.
- The Gram-Schmidt proof has three linked parts at every prefix: the spans agree, each new residual is orthogonal to all prior vectors, and linear independence of the inputs makes every residual nonzero.
- To prove nonzero, a zero residual would express u_j as a combination of the earlier v_i, and therefore of the earlier u_i. Normalize only after establishing nonzero.
- The source page 11 switches the subspace label V to W. Use one subspace label consistently.
- The source page 11 PDF export drops the algorithm image; original video frame 1504 seconds contains the complete algorithm. Preserve video frames for its buildup.
- The source p14 uses u1=(1,1,1,1), u2=(2,1,0,1), u3=(1,1,2,1); v3=(1,-1,1,-1)/4. Multiplying v3 by 4 clears the denominator without changing its direction or span.
- The QR factor R, the x2=x4 projector, the new input x=(2,3,-1,5), and the dependent-input example are explicitly derived lesson extensions. The source source example is the three-column Gram-Schmidt computation.
- Source animation around 1688–1768 seconds labels its starting vectors v_i and orthogonal intermediate vectors u_i, reversing the surrounding slides. Explain the animation using directions and stages or state its local labels when quoting a frame.
