"""WER, SNR, EER examples for What Does a Network Layer Hear?"""

test_clean = {
    "pure-LSTM": (30.98, 25.45),
    "VGG-LSTM": (29.55, 22.51),
}
for name, (before, after) in test_clean.items():
    absolute_pp = before - after
    relative_percent = absolute_pp / before * 100
    print(f"{name}: {before:.2f}% -> {after:.2f}%; "
          f"drop {absolute_pp:.2f} percentage points; "
          f"relative drop {relative_percent:.6f}%")


snrs_db = [20, 10, 0]
for snr_db in snrs_db:
    speech_to_noise_power = 10 ** (snr_db / 10)
    noise_to_speech_rms = 10 ** (-snr_db / 20)
    print(f"SNR {snr_db:2d} dB: speech/noise power = "
          f"{speech_to_noise_power:.6f}; noise/speech RMS = "
          f"{noise_to_speech_rms:.6f}")
ratio_10_to_20 = 10 ** (-10 / 20) / 10 ** (-20 / 20)
print(f"Noise RMS at 10 dB / at 20 dB = {ratio_10_to_20:.6f}")


genuine_scores = [0.9, 0.8, 0.7, 0.6, 0.4]
impostor_scores = [0.7, 0.3, 0.2, 0.1, 0.0]
thresholds = [0.25, 0.5, 0.75]
for threshold in thresholds:
    false_accepts = sum(score >= threshold for score in impostor_scores)
    false_rejects = sum(score < threshold for score in genuine_scores)
    far = false_accepts / len(impostor_scores)
    frr = false_rejects / len(genuine_scores)
    print(f"threshold {threshold:.2f}: FAR {far:.0%}; FRR {frr:.0%}"
          + ("; equal error rate = 20%" if far == frr == 0.2 else ""))
