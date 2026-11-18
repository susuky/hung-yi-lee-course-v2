"""GAN evaluation examples from the 2018 illustrated lesson.
Run: python content/examples/gan_evaluation_2018.py
All probabilities use natural logarithms. No model downloads are needed.
"""
import json
import math


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def inception_score(rows):
    marginal = [sum(row[k] for row in rows) / len(rows)
                for k in range(len(rows[0]))]
    conditional_entropy = sum(entropy(row) for row in rows) / len(rows)
    log_score = entropy(marginal) - conditional_entropy
    return {"marginal": marginal, "H_marginal": entropy(marginal),
            "mean_H_conditional": conditional_entropy,
            "log_IS": log_score, "IS": math.exp(log_score)}


def collision_probability(sample_size, support_size):
    # Independent uniform draws from support_size discrete outcomes.
    if sample_size > support_size:
        return 1.0
    log_no_collision = sum(math.log1p(-i / support_size)
                           for i in range(sample_size))
    return -math.expm1(log_no_collision)


def support_at_half_collision(sample_size):
    lo, hi = sample_size, sample_size * sample_size * 2
    for _ in range(70):
        mid = (lo + hi) / 2
        if collision_probability(sample_size, mid) > 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def kde(x, centers, sigma):
    normalizer = sigma * math.sqrt(2 * math.pi)
    return sum(math.exp(-0.5 * ((x - mu) / sigma) ** 2) / normalizer
               for mu in centers) / len(centers)


def minibatch_similarity(features):
    # One learned feature, one minibatch kernel; includes self-similarity.
    return [sum(math.exp(-abs(x - y)) for y in features)
            for x in features]


def fid_1d(mean_real, variance_real, mean_generated, variance_generated):
    return ((mean_real - mean_generated) ** 2
            + (math.sqrt(variance_real) - math.sqrt(variance_generated)) ** 2)


def run():
    cases = {
        "sharp_diverse": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "sharp_collapsed": [[1, 0, 0]] * 3,
        "uniform_uncertain": [[1/3, 1/3, 1/3]] * 3,
        "soft_diverse": [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        "repeated_prototypes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 100,
    }
    return {
        "IS": {name: inception_score(rows) for name, rows in cases.items()},
        "likelihood": {
            "good_mean_log": sum(math.log(p) for p in [0.5, 0.25, 0.25])/3,
            "noise_mixture_log_penalty": math.log(100),
            "penalty_bits_per_dimension_rgb32": math.log2(100)/(32*32*3),
        },
        "KDE_at_zero_centers_minus1_plus1":
            {str(sigma): kde(0, [-1, 1], sigma) for sigma in [0.1, 1, 5]},
        "birthday": {
            "heuristic_400_squared": 400**2,
            "uniform_N_at_50pct_approx": 400*399/(2*math.log(2)),
            "uniform_N_at_50pct_product": support_at_half_collision(400),
            "P_collision_400_N160000": collision_probability(400, 160000),
            "P_collision_1000_N1000000": collision_probability(1000, 1000000),
        },
        "missing_one_percent_mode": {str(n): (1-0.01)**n for n in [100, 299, 500]},
        "minibatch": {
            "collapsed_0_0_0": minibatch_similarity([0, 0, 0]),
            "spread_minus2_0_plus2": minibatch_similarity([-2, 0, 2]),
        },
        "FID": {
            "same_mean_different_std": fid_1d(0, 1, 0, 4),
            "shifted_and_spread": fid_1d(0, 1, 2, 4),
            "same_first_two_moments": fid_1d(0, 1, 0, 1),
        },
        "generator_logit_gradients_at_D_0_001":
            {"minimax": -0.001, "non_saturating": 0.001-1},
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
