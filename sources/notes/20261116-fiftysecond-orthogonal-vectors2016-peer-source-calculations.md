# 正交向量原課：獨立計算

## video_example

```json
{
  "columns": [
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
  "squared_lengths": [
    "14",
    "3",
    "42"
  ],
  "lengths": [
    "sqrt(14)",
    "sqrt(3)",
    "sqrt(42)"
  ],
  "normalized_columns": [
    [
      "sqrt(14)/14",
      "sqrt(3)/3",
      "5*sqrt(42)/42"
    ],
    [
      "sqrt(14)/7",
      "sqrt(3)/3",
      "-2*sqrt(42)/21"
    ],
    [
      "3*sqrt(14)/14",
      "-sqrt(3)/3",
      "sqrt(42)/42"
    ]
  ],
  "inverse": [
    [
      "1/14",
      "1/7",
      "3/14"
    ],
    [
      "1/3",
      "1/3",
      "-1/3"
    ],
    [
      "5/42",
      "-2/21",
      "1/42"
    ]
  ],
  "determinant": "-42",
  "normalized_determinant": "-1"
}
```

## derived_isolation_example

```json
{
  "coefficients": [
    [
      "1"
    ],
    [
      "-2"
    ],
    [
      "3"
    ]
  ],
  "linear_combination": [
    [
      "14"
    ],
    [
      "-12"
    ],
    [
      "8"
    ]
  ],
  "inner_products": [
    [
      "14"
    ],
    [
      "-6"
    ],
    [
      "126"
    ]
  ],
  "squared_norm": "404"
}
```

## zero_counterexample

```json
{
  "columns": [
    [
      "1",
      "1",
      "5",
      "0"
    ],
    [
      "2",
      "1",
      "-4",
      "0"
    ],
    [
      "3",
      "-1",
      "1",
      "0"
    ]
  ],
  "null_coefficients": [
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
      "1"
    ]
  ],
  "rank": "3"
}
```

## converse_counterexamples

```json
{
  "independent_columns": [
    [
      "1",
      "1"
    ],
    [
      "0",
      "1"
    ]
  ],
  "independent_gram": [
    [
      "1",
      "1"
    ],
    [
      "1",
      "2"
    ]
  ],
  "unit_columns": [
    [
      "1",
      "sqrt(2)/2"
    ],
    [
      "0",
      "sqrt(2)/2"
    ]
  ],
  "unit_gram": [
    [
      "1",
      "sqrt(2)/2"
    ],
    [
      "sqrt(2)/2",
      "1"
    ]
  ]
}
```

## deck_only_basis_example

```json
{
  "source_page": "9",
  "covered_in_this_video": "False",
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
  "dot_products": [
    [
      "10"
    ],
    [
      "4"
    ],
    [
      "8"
    ]
  ],
  "orthogonal_coordinates": [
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
  "orthonormal_coordinates": [
    [
      "5*sqrt(14)/7"
    ],
    [
      "4*sqrt(3)/3"
    ],
    [
      "4*sqrt(42)/21"
    ]
  ],
  "reconstruction": [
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
  "squared_norm": "14",
  "derived_partial_projector": [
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
  "derived_partial_projection": [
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
  "derived_residual": [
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

## deck_only_line_example

```json
{
  "source_pages": [
    "6",
    "7"
  ],
  "covered_in_this_video": "False",
  "u": [
    [
      "2"
    ],
    [
      "1"
    ]
  ],
  "v": [
    [
      "4"
    ],
    [
      "1"
    ]
  ],
  "projection": [
    [
      "18/5"
    ],
    [
      "9/5"
    ]
  ],
  "residual": [
    [
      "2/5"
    ],
    [
      "-4/5"
    ]
  ],
  "distance": "2*sqrt(5)/5"
}
```

## 推導條件

- Work in Euclidean real vector spaces. Orthogonal set checks distinct members only; a singleton including {0} is orthogonal vacuously.
- For a finite orthogonal family of nonzero vectors, taking the inner product of sum c_j v_j=0 with each v_i gives c_i ||v_i||^2=0, hence every c_i=0.
- In R^n, an orthogonal family of nonzero vectors has at most n members. Exactly n gives a basis.
- Orthonormality requires pairwise orthogonality and unit lengths; normalization is defined for every nonzero vector and preserves zero pairwise products.
- Unit vectors need not be pairwise orthogonal. Linear independence alone does not imply orthogonality.
- For a matrix Q with orthonormal columns, Q^T Q=I_k. Q Q^T is a projection; it equals I_n only when the columns span R^n.
- PDF pages 5–11 are not covered in this 581.632-second recording. Orthogonal coordinates and Gram–Schmidt belong to the deck continuation; label any bridge as a supplement.
- The original page 7 generic diagram places v above its line, but the numeric v=(4,1), u=(2,1) lies below the line; use a freshly computed numeric diagram when explaining those coordinates.
