# MAML 2019 numerical review guide

Root: experiments/output/maml-2019/
Program: experiments/maml_sine2019.py
All 12 main runs have completed with exit 0; 36,000 outer Adam updates are fixed.

## Data and parameters

Each seed 17/29/43 has training-tape.npz and evaluation-tasks.npz.
Training tape: amplitude, phase [3000,8]; support_x and query_x [3000,8,10,1]; initial [1761].
Targets are made in Torch float32 as a*sin(x+b). Initial, task tape, and validation/test tasks are identical across methods within one seed.
Amplitude .1–5; phase 0–2π; x −5–5. This full-cycle case follows Reptile and the HW13 sine notebook, while the original Finn data_generator uses sin(x−phase) with phase 0–π.
Dev 128 tasks and test 256 tasks each have 10 fixed support points and a shared 101-point x grid. Their amplitude/phase/support/query/targets are stored.
Parameter order: W1[40,1], b1[40], W2[40,40], b2[40], W3[1,40], b3[1]; row-major flatten; 1761 values.
ReLU after layers 1 and 2. No normalization, dropout, clipping or weight decay.
Initialization is exactly the saved NumPy vector. Weight bounds ±1/sqrt(fan_in); every bias bound ±1/sqrt(40), including first-layer bias.
Training and saved arrays float32. Torch CPU, 1 thread per seed process.

## Four methods

Support loss per task is mean of 10 squared errors; query loss is similarly a mean. Meta-gradients average 8 tasks.
MAML: gS=grad LS(theta), phi=theta−.01*gS; outer objective mean LQ(phi), differentiated through the support gradient.
FOMAML: same phi and LQ, detach gS, retain identity theta→phi.
Reptile2: theta1=theta−.01*gS; theta2=theta1−.01*gQ(theta1); outer gradient is mean((theta−theta2)/(.02)). This is the average of two successive task gradients in exact arithmetic; actual saved calculation uses the subtraction expression in float32.
Pooled: mean squared error on the concatenated 20 support/query points, then average tasks.
Every method uses outer Adam lr .001, betas .9/.999, eps 1e−8, foreach=False; no momentum beyond Adam, no weight decay.
36,000 is the number of outer optimizer updates. The number of inner derivative calls differs by method and is described separately.

## Per method files in seed-N/

METHOD-training.npz:
- weights [3001,1761], gradient [3000,1761], gradient_norm [3000].
- losses [3000,3] = support loss; query after one update (pooled: query before update); recorded query objective (pooled: average support/query).
- Reptile's recorded query objective is diagnostic. Its update is the displacement gradient above.
- checkpoint_steps [31] = 0,100,...,3000; checkpoint_weights; dev_mse.
- selected, final; Adam first and final m/v. First m/v arrays are algebraic .1*g and .001*g²; final m/v are actual optimizer state.
- Every outer gradient and before/after parameter is preserved. Task tapes permit independent forward/backward replay.

METHOD-first-step.npz:
8-task support_x/y, query_x/y, support_loss, query_after_one,
support_gradient, adapted_once, query_gradient_at_adapted, support_hvp_query.
Four mathematical meta-gradient alternatives plus actual_outer_gradient and after_outer.
HVP is HS @ gQ; full meta-gradient mean(gQ−.01*HVP).
The first diagnostics are computed before any outer update, so all four method files should agree for a given seed.
reptile2_meta_gradient here uses (gS+gQ)/2; actual_outer_gradient is the float32 displacement expression.

METHOD-{selected,final}-{dev,test}.npz:
steps [0,1,5,10,32], mse [5,n_tasks], support_mse,
predictions [5,n_tasks,101], adapted_weights [5,n_tasks,1761].
All methods adapt using identical support data and plain SGD .01. Query grid labels never enter adaptation.
random-initial-evaluation.npz contains the same evaluation for the common initial vector.

METHOD-result.json and seed-N/results.json: selection, timings and aggregate metrics.
Selection is strictly lowest dev mean MSE after ONE adaptation step, earliest checkpoint on equality, including step 0.
Selected pooled step is 100 for seeds17/29 and 0 for seed43. Preserve this result and display final separately.
Reptile2 many-step test adaptation can worsen while support loss falls; preserve this result.
Main pooled and Reptile2 compare the exact chosen settings; these are not numerical reproductions of the papers' much longer inner loops.

## Review scope

No retraining needed. Rebuild task-level forward/gradient and Hessian-vector products independently, replay saved Adam gradients, and check checkpoints/selection/evaluation.
In float32, ReLU branch changes near zero or subtraction of near-equal theta values can produce small cross-runtime differences. Record the affected tensor/step, actual magnitude, and calculation ordering; compare labels or selection only where mathematically meaningful.
Notebook and mechanism outputs will be added after execution, with their exact paths and new update counts.
