"""Run: python generation.py. Known-noise reconstruction and controlled noise-estimation error."""
import json,math,random
SEED=21
SAMPLES=2000
NOISE_ESTIMATION_STD=0.05
def run():
    rng=random.Random(SEED);abar=1.0;rows=[]
    for t in range(1000):
        beta=0.0001+(0.02-0.0001)*t/999
        abar*=1-beta
        if t not in [0,49,199,999]:continue
        exact_error=estimated_error=0.0
        for _ in range(SAMPLES):
            x0=rng.gauss(0,1);eps=rng.gauss(0,1)
            xt=math.sqrt(abar)*x0+math.sqrt(1-abar)*eps
            exact=(xt-math.sqrt(1-abar)*eps)/math.sqrt(abar)
            predicted_eps=eps+rng.gauss(0,NOISE_ESTIMATION_STD)
            estimated=(xt-math.sqrt(1-abar)*predicted_eps)/math.sqrt(abar)
            exact_error+=(exact-x0)**2;estimated_error+=(estimated-x0)**2
        rows.append({"step":t+1,"alpha_bar":abar,"known_noise_mse":exact_error/SAMPLES,
                     "estimated_noise_mse":estimated_error/SAMPLES,
                     "predicted_mse":(1-abar)/abar*NOISE_ESTIMATION_STD**2})
    return {"seed":SEED,"samples":SAMPLES,"noise_estimation_std":NOISE_ESTIMATION_STD,"runs":rows}
if __name__=="__main__":print(json.dumps(run(),indent=2))
