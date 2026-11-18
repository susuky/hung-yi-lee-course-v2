"""Conditional Generation 2018: small, exactly enumerable CPU experiments.

Run: python conditional_generation_2018.py
Requires NumPy. No images or external data are downloaded.
Rows are conditions [cat, train]; columns are image classes [cat, train].
The four-cell GAN enumerates the expectation over its tiny sample space.
"""

import json
import numpy as np


def softmax_rows(logits):
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def discriminator_loss_and_gradient(phi, theta, real, wrong):
    # Each of real/fake/wrong has total mass 1, matching the lecture's
    # separate 1/m averages for its three groups.
    fake = 0.5 * softmax_rows(theta)
    loss = np.sum(real * np.logaddexp(0.0, -phi))
    loss += np.sum((fake + wrong) * np.logaddexp(0.0, phi))
    gradient = (real + fake + wrong) * sigmoid(phi) - real
    return float(loss), gradient


def generator_loss_and_gradient(phi, theta):
    q = softmax_rows(theta)
    cost = np.logaddexp(0.0, -phi)  # -log(sigmoid(phi))
    loss = np.sum(0.5 * q * cost)
    gradient = 0.5 * q * (cost - (q * cost).sum(axis=1, keepdims=True))
    return float(loss), gradient


def four_cell_gan(steps=5000, learning_rate=0.2):
    real = np.eye(2) / 2
    wrong = np.fliplr(real)
    theta = np.log(np.array([[0.1, 0.9], [0.9, 0.1]]))
    phi = np.zeros((2, 2))
    checkpoints = []
    for step in range(steps + 1):
        if step in {0, 100, 1000, steps}:
            q = softmax_rows(theta)
            checkpoints.append({
                "step": step,
                "q_image_given_condition": q.tolist(),
                "correct_condition_probability": float(np.trace(q) / 2),
                "D_pair_probability": sigmoid(phi).tolist(),
            })
        if step == steps:
            break
        # D sees G's current distribution; update only D's table phi.
        _, grad_d = discriminator_loss_and_gradient(phi, theta, real, wrong)
        phi -= learning_rate * grad_d
        # G sees the new fixed D; update only G's table theta.
        _, grad_g = generator_loss_and_gradient(phi, theta)
        theta -= learning_rate * grad_g
    return checkpoints


def receptive_fields():
    width, field, jump = 256, 1, 1
    rows = []
    for stride in [2, 2, 2, 1, 1]:
        field += (4 - 1) * jump
        jump *= stride
        width = (width + 2 * 1 - 4) // stride + 1
        rows.append({"kernel": 4, "stride": stride, "width": width,
                     "receptive_field": field, "jump": jump})
    return rows


def run():
    futures = np.array([[1.0, 0.0], [0.0, 1.0]])
    average = futures.mean(axis=0)
    mse_at_average = float(np.mean((futures - average) ** 2))
    mse_at_left = float(np.mean((futures - futures[0]) ** 2))
    real = np.eye(2) / 2
    swapped = np.fliplr(real)
    d_loss = -sum(np.log(a).mean() for a in [
        np.array([0.8, 0.9]),
        1 - np.array([0.3, 0.2]),
        1 - np.array([0.1, 0.4]),
    ])
    output = {
        "two_futures": {"conditional_mean": average.tolist(),
                        "mse_mean_over_samples_and_pixels": mse_at_average,
                        "mse_at_one_sharp_future": mse_at_left},
        "same_marginal_wrong_condition": {
            "real_joint": real.tolist(), "swapped_joint": swapped.tolist(),
            "real_image_marginal": real.sum(axis=0).tolist(),
            "swapped_image_marginal": swapped.sum(axis=0).tolist(),
            "swapped_condition_accuracy": float(np.trace(swapped)),
        },
        "lecture_loss_example": {"D_loss_three_group_means": float(d_loss),
                                 "G_loss": float(-np.log([0.3, 0.2]).mean()),
                                 "G_loss_after_score_doubles": float(-np.log([0.6, 0.4]).mean())},
        "patchgan": receptive_fields(),
        "conditional_gan_training": four_cell_gan(),
    }
    return output


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
