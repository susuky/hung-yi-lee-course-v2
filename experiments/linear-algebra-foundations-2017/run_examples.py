from pathlib import Path
import argparse,json,platform,time
import numpy as np
from core import DEFAULT_CONFIG,compute_examples,save_results
from make_figures import make_figures

def main():
    p=argparse.ArgumentParser(description="Run the worked linear algebra examples and draw their figures.")
    p.add_argument("--seed",type=int,default=DEFAULT_CONFIG["seed"])
    p.add_argument("--pca-shift",type=float,nargs=2,default=DEFAULT_CONFIG["pca_shift"],metavar=("X","Y"))
    p.add_argument("--rank-rcond",type=float,default=DEFAULT_CONFIG["rank_rcond"])
    p.add_argument("--ridge-alpha",type=float,default=DEFAULT_CONFIG["ridge_alpha"])
    p.add_argument("--fd-eps",type=float,default=DEFAULT_CONFIG["fd_eps"])
    p.add_argument("--gd-lr",type=float,default=DEFAULT_CONFIG["gd_lr"])
    p.add_argument("--gd-steps",type=int,default=DEFAULT_CONFIG["gd_steps"])
    p.add_argument("--output-dir",type=Path,default=Path("outputs/manual"))
    args=p.parse_args()
    config={k:getattr(args,k) for k in DEFAULT_CONFIG}
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    r=compute_examples(config);save_results(r,out/"results.json")
    figures=make_figures(r,out/"figures")
    c=r["calculus"]
    finite_differences={name:float(np.max(np.abs(c[a]-c[b]))) for name,a,b in [
        ("chain","gradient_wrt_x","chain_fd"),("general_quadratic","general_quadratic_gradient","general_quadratic_fd"),
        ("hessian","general_quadratic_hessian","hessian_fd"),("matrix_gradient","matrix_gradient","matrix_gradient_fd"),
        ("determinant","det_gradient","det_gradient_fd"),("singular_determinant","singular_det_gradient","singular_det_gradient_fd"),
        ("logdet","logdet_gradient","logdet_gradient_fd"),("nonsymmetric_logdet","general_logdet_gradient","general_logdet_gradient_fd")]}
    record={"configuration":r["configuration"],"python":platform.python_version(),"numpy":np.__version__,
        "elapsed_seconds":time.perf_counter()-start,"figures":len(figures),"output_directory":str(out),
        "finite_difference_max_abs_errors":finite_differences,
        "penrose_equation_max_abs_errors":r["svd"]["penrose_equation_max_errors"],
        "centered_pca_sse":r["pca"]["centered"]["squared_error"],"origin_pca_sse":r["pca"]["uncentered"]["squared_error"],
        "selected_cutoff_solution":r["svd"]["selected_cutoff_solution"].tolist(),
        "ridge_solution":r["svd"]["ridge_solution"].tolist(),
        "gradient_descent_start":r["gradient_descent"]["history"][0]["loss"],
        "gradient_descent_end":r["gradient_descent"]["history"][-1]["loss"]}
    save_results(record,out/"run-record.json")
    print(json.dumps(record,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
