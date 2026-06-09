import numpy as np


class StabilityTracker:
    def __init__(self, max_len=8):
        self.recent_pitches = []
        self.max_len = max_len

    def update(self, pitch_hz):
        if pitch_hz <= 0:
            return 0.0

        self.recent_pitches.append(pitch_hz)

        if len(self.recent_pitches) > self.max_len:
            self.recent_pitches.pop(0)

        if len(self.recent_pitches) < 3:
            return 0.0

        average_pitch = np.mean(self.recent_pitches)
        pitch_variation = np.std(self.recent_pitches)

        if average_pitch <= 0:
            return 0.0

        stability_value = pitch_variation / average_pitch
        return float(stability_value)


def rms_volume(samples):
    if len(samples) == 0:
        return 0.0

    samples = samples.astype(np.float32)
    squared_samples = samples * samples
    average_power = np.mean(squared_samples)
    volume = np.sqrt(average_power)

    return float(volume)


def detect_pitch_autocorrelation(
    samples,
    sample_rate,
    min_freq=180.0,
    max_freq=1200.0,
    volume_threshold=0.005
):
    samples = samples.astype(np.float32)

    if samples.ndim > 1:
        samples = samples[:, 0]

    volume = rms_volume(samples)

    if volume < volume_threshold:
        return 0.0

    samples = samples - np.mean(samples)

    window = np.hanning(len(samples))
    samples = samples * window

    correlation = np.correlate(samples, samples, mode="full")
    correlation = correlation[len(correlation) // 2:]

    min_lag = int(sample_rate / max_freq)
    max_lag = int(sample_rate / min_freq)

    if max_lag >= len(correlation):
        max_lag = len(correlation) - 1

    if min_lag >= max_lag:
        return 0.0

    search_area = correlation[min_lag:max_lag]

    if len(search_area) == 0:
        return 0.0

    best_lag = np.argmax(search_area) + min_lag

    if best_lag <= 0:
        return 0.0

    peak_strength = correlation[best_lag]
    zero_lag_strength = correlation[0]

    if peak_strength < 0.1 * zero_lag_strength:
        return 0.0

    detected_frequency = sample_rate / best_lag

    return float(detected_frequency)