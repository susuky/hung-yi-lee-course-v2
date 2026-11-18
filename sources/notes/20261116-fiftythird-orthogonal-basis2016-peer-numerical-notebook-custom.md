# 正交基底獨立數值：notebook-custom

{
  "status": "passed",
  "dataset": "notebook-custom",
  "arrays": 1113,
  "exact_arrays": 968,
  "float_arrays": 145,
  "saved_values": 7306,
  "comparison_groups": 2589,
  "compared_values": 15866,
  "failures": [],
  "created_at": "2026-11-16T20:57:31.857169+00:00",
  "author_builds_rerun": 0,
  "method": "Exact GS residuals use projectors formed from RREF-independent original prefix columns, separately from the author's recursive GS; saved arrays and identities are all compared. Float CGS/MGS columns are checked against their arithmetic recurrences; QR is compared with an independently implemented Householder factorization; every saved matrix and error is checked.",
  "reviewer_correction": {
    "reason": "Reviewer prefix matching included the separate normalization_alone control in normalization. The longest named control prefix now determines membership.",
    "initial_process": "98dbdb8853e649498ed93ac906ddcce8",
    "initial_process_exit_code": 1,
    "numerical_values_failed_in_initial_run": 0,
    "rechecked_control": "normalization",
    "recheck_groups": 109,
    "recheck_values": 709,
    "rechecked_exact_arrays": 54,
    "author_builds_rerun": 0,
    "main_and_seed73_reviews_repeated": false,
    "status": "passed"
  },
  "corrected_at": "2026-11-16T20:58:51.060711+00:00"
}
