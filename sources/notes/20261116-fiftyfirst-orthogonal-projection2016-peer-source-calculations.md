# 正交投影原課：獨立計算

所有原課矩陣、R4核、直線/平面投影、連桿資料與五點二次擬合已用精確分數核算。

## R4_source_subspace

```json
{
  "A_rows": [
    [
      "1",
      "1",
      "-1",
      "4"
    ],
    [
      "1",
      "-1",
      "1",
      "2"
    ]
  ],
  "C_columns": [
    [
      "1",
      "1"
    ],
    [
      "1",
      "-1"
    ],
    [
      "-1",
      "1"
    ],
    [
      "4",
      "2"
    ]
  ],
  "kernel_basis": [
    [
      "0",
      "-3"
    ],
    [
      "1",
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
  "gram": [
    [
      "19",
      "7"
    ],
    [
      "7",
      "7"
    ]
  ],
  "gram_inverse": [
    [
      "1/12",
      "-1/12"
    ],
    [
      "-1/12",
      "19/84"
    ]
  ],
  "P": [
    [
      "1/7",
      "-1/7",
      "1/7",
      "2/7"
    ],
    [
      "-1/7",
      "10/21",
      "-10/21",
      "1/21"
    ],
    [
      "1/7",
      "-10/21",
      "10/21",
      "-1/21"
    ],
    [
      "2/7",
      "1/21",
      "-1/21",
      "19/21"
    ]
  ],
  "P_perp": [
    [
      "6/7",
      "1/7",
      "-1/7",
      "-2/7"
    ],
    [
      "1/7",
      "11/21",
      "10/21",
      "-1/21"
    ],
    [
      "-1/7",
      "10/21",
      "11/21",
      "1/21"
    ],
    [
      "-2/7",
      "-1/21",
      "1/21",
      "2/21"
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
    ],
    [
      "4"
    ]
  ],
  "derived_projection": [
    [
      "10/7"
    ],
    [
      "-3/7"
    ],
    [
      "3/7"
    ],
    [
      "27/7"
    ]
  ],
  "derived_residual": [
    [
      "-3/7"
    ],
    [
      "17/7"
    ],
    [
      "18/7"
    ],
    [
      "1/7"
    ]
  ],
  "derived_coefficients": [
    [
      "1/2"
    ],
    [
      "13/14"
    ]
  ]
}
```

## line_source_example

```json
{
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
  "coefficient": "9/5",
  "P": [
    [
      "4/5",
      "2/5"
    ],
    [
      "2/5",
      "1/5"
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

## plane_source_example

```json
{
  "C": [
    [
      "1",
      "-2"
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
  "gram": [
    [
      "2",
      "-2"
    ],
    [
      "-2",
      "5"
    ]
  ],
  "gram_inverse": [
    [
      "5/6",
      "1/3"
    ],
    [
      "1/3",
      "1/3"
    ]
  ],
  "P": [
    [
      "5/6",
      "1/6",
      "-1/3"
    ],
    [
      "1/6",
      "5/6",
      "1/3"
    ],
    [
      "-1/3",
      "1/3",
      "1/3"
    ]
  ],
  "input": [
    [
      "1"
    ],
    [
      "3"
    ],
    [
      "4"
    ]
  ],
  "coefficients": [
    [
      "4"
    ],
    [
      "2"
    ]
  ],
  "projection": [
    [
      "0"
    ],
    [
      "4"
    ],
    [
      "2"
    ]
  ],
  "residual": [
    [
      "1"
    ],
    [
      "-1"
    ],
    [
      "2"
    ]
  ],
  "distance": "sqrt(6)"
}
```

## rod_source_data

```json
{
  "x": [
    "13/5",
    "68/25",
    "11/4",
    "267/100",
    "67/25"
  ],
  "y": [
    [
      "2"
    ],
    [
      "21/10"
    ],
    [
      "21/10"
    ],
    [
      "203/100"
    ],
    [
      "51/25"
    ]
  ],
  "C": [
    [
      "1",
      "13/5"
    ],
    [
      "1",
      "68/25"
    ],
    [
      "1",
      "11/4"
    ],
    [
      "1",
      "267/100"
    ],
    [
      "1",
      "67/25"
    ]
  ],
  "gram": [
    [
      "5",
      "671/50"
    ],
    [
      "671/50",
      "180161/5000"
    ]
  ],
  "rhs": [
    [
      "1027/100"
    ],
    [
      "275743/10000"
    ]
  ],
  "coefficient": [
    [
      "897/16150"
    ],
    [
      "481/646"
    ]
  ],
  "coefficient_decimal": [
    "0.0555417956656346749",
    "0.744582043343653251"
  ],
  "fitted": [
    [
      "16081/8075"
    ],
    [
      "6721/3230"
    ],
    [
      "135863/64600"
    ],
    [
      "26403/12920"
    ],
    [
      "16562/8075"
    ]
  ],
  "residual": [
    [
      "69/8075"
    ],
    [
      "31/1615"
    ],
    [
      "-203/64600"
    ],
    [
      "-877/64600"
    ],
    [
      "-89/8075"
    ]
  ],
  "sse": "4891/6460000",
  "new_x": "53/20",
  "prediction_exact": "7709/3800",
  "prediction_decimal": "2.02868421052631579",
  "source_rounded_coefficient": [
    [
      "7/125"
    ],
    [
      "149/200"
    ]
  ],
  "source_rounded_prediction": "8121/4000",
  "prediction_difference": "119/76000",
  "x_mean": "671/250",
  "y_mean": "1027/500",
  "Sxx": "323/25000",
  "Sxy": "481/50000"
}
```

## quadratic_source_data

```json
{
  "x": [
    "0",
    "1",
    "2",
    "3",
    "7/2"
  ],
  "y": [
    [
      "100"
    ],
    [
      "118"
    ],
    [
      "92"
    ],
    [
      "48"
    ],
    [
      "7"
    ]
  ],
  "C": [
    [
      "1",
      "0",
      "0"
    ],
    [
      "1",
      "1",
      "1"
    ],
    [
      "1",
      "2",
      "4"
    ],
    [
      "1",
      "3",
      "9"
    ],
    [
      "1",
      "7/2",
      "49/4"
    ]
  ],
  "gram": [
    [
      "5",
      "19/2",
      "105/4"
    ],
    [
      "19/2",
      "105/4",
      "631/8"
    ],
    [
      "105/4",
      "631/8",
      "3969/16"
    ]
  ],
  "rhs": [
    [
      "365"
    ],
    [
      "941/2"
    ],
    [
      "4015/4"
    ]
  ],
  "coefficient": [
    [
      "127364/1261"
    ],
    [
      "37535/1261"
    ],
    [
      "-20310/1261"
    ]
  ],
  "coefficient_decimal": [
    "101.002379064234734",
    "29.7660586835844568",
    "-16.1062648691514671"
  ],
  "fitted": [
    [
      "127364/1261"
    ],
    [
      "144589/1261"
    ],
    [
      "121194/1261"
    ],
    [
      "57179/1261"
    ],
    [
      "9939/1261"
    ]
  ],
  "residual": [
    [
      "-1264/1261"
    ],
    [
      "4209/1261"
    ],
    [
      "-5182/1261"
    ],
    [
      "3349/1261"
    ],
    [
      "-1112/1261"
    ]
  ],
  "sse": "46486/1261",
  "source_rounded_coefficient": [
    [
      "101"
    ],
    [
      "2977/100"
    ],
    [
      "-1611/100"
    ]
  ],
  "rounded_residual": [
    [
      "-1"
    ],
    [
      "167/50"
    ],
    [
      "-41/10"
    ],
    [
      "67/25"
    ],
    [
      "-339/400"
    ]
  ],
  "rounded_sse": "5898601/160000"
}
```

## 推導條件

- For arbitrary S, S perp is a subspace: zero is included and dot products with every member of S are preserved at zero under linear combinations.
- (span S) perp equals S perp by linearity; a basis suffices to test all of W.
- For arbitrary nonempty S, S intersect S perp = S intersect {0}. For subspace W this is {0}; S={(1,0)} gives empty intersection.
- Use Row(A) perp=Null(A) and rank-nullity to prove dim W+dim W perp=n. Union of the two bases is independent by zero intersection, and has n vectors; this establishes the unique split without circular use of projection.
- For u=w+z with z perpendicular to W, ||u-wprime|| squared = ||z|| squared+||w-wprime|| squared. Equality holds exactly at wprime=w.
- Linearity follows by adding the two unique W/W-perp decompositions and separately scaling them.
- When C has independent columns, a transpose C transpose C a = ||Ca|| squared >0 for nonzero a. This proves Gram invertibility and yields normal equations and the projection formula.
- Least squares yields a unique fitted vector in Col(A). Coefficients are unique precisely when A has independent columns; otherwise all coefficient solutions differ by Null(A).
- Ordinary least squares sums vertical residuals in the x-y data plot. Its orthogonality statement lives in observation space R^n.
- For polynomial columns 1,x,...,x^d, at least d+1 distinct data inputs give full column rank by the root count of a nonzero degree-d polynomial.
