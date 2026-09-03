# Feature description

This is the reference for every column in the dataset, the first 78 signal-adjacent columns of
`raw_plus_features_*.csv`, in the exact order they appear.



## Group 1 — RR-interval / heart-rate-variability, time-domain (38)

All of these are computed from the valid RR sequence `r` (seconds) and its successive differences
`d = diff(r)`, unless noted otherwise.

| Feature | Description |
|---|---|
| `n_qrs` | Number of detected QRS complexes (`len(r) + 1`). |
| `n_valid_rr` | Number of RR intervals that passed the `[0.30, 2.50]`s plausibility filter. |
| `rr_mean_s` | Mean RR interval. |
| `rr_median_s` | Median RR interval. |
| `rr_std_s` | Standard deviation of RR intervals. |
| `rr_cv` | Coefficient of variation of RR intervals (`std / mean`). |
| `rr_iqr_s` | Interquartile range (75th − 25th percentile) of RR intervals. |
| `rr_min_s` | Minimum RR interval. |
| `rr_max_s` | Maximum RR interval. |
| `rr_range_s` | `max − min` RR interval. |
| `rr_rmssd_s` | Root-mean-square of successive RR differences (`d`) — the classic short-term HRV statistic. |
| `rr_cvsd` | RMSSD normalized by mean RR (`rmssd / mean`). |
| `rr_pnn50` | Fraction of `|d|` exceeding 50 ms. |
| `rr_pnn20` | Fraction of `|d|` exceeding 20 ms. |
| `delta_rr_mad_s` | Median absolute deviation of `d` (scaled to be a consistent estimator of std under Gaussian `d`). |
| `drr_mean_s` | Mean of `d`. |
| `drr_std_s` | Standard deviation of `d`. |
| `drr_skew` | Skewness of `d`. |
| `rr_sd1` | Poincaré-plot short-term variability: `sqrt(0.5) * std(d)`. |
| `rr_sd2` | Poincaré-plot long-term variability: `sqrt(max(0, 2*var(r) - 0.5*var(d)))`. |
| `rr_sd1_sd2` | Ratio `SD1 / SD2`. |
| `rr_skew` | Skewness of the RR-interval distribution. |
| `rr_kurtosis` | Kurtosis of the RR-interval distribution. |
| `rr_sampen` | Sample entropy of `r` (Chebyshev-distance, small-N formulation) — a regularity/complexity measure; AF's irregular rhythm tends to raise this. |
| `rr_autocorr_lag1` | Lag-1 autocorrelation of `r`. |
| `rr_autocorr_lag2` | Lag-2 autocorrelation of `r`. |
| `rr_turning_point_ratio` | Fraction of interior points of `r` that are local extrema — a classic irregularity index. |
| `rr_hjorth_mobility` | Hjorth mobility of `r` (`sqrt(var(diff(r)) / var(r))`). |
| `rr_hjorth_complexity` | Hjorth complexity of `r` (second-order analogue of mobility). |
| `rr_hist_entropy` | Shannon entropy of a 5-bin histogram of `r` over `[0.30, 2.50]`s. |
| `rr_mean_hr_bpm` | Mean heart rate in bpm (`60 / rr_mean_s`). |
| `signal_mad` | Median absolute deviation of `x` (the already-MAD-normalized signal) — **always exactly 1.0 by construction** (MAD of a MAD-normalized signal is trivially 1), a known dead/circular feature, kept as-is (see project notes). |
| `highfreq_power_ratio` | Fraction of spectral power in `[0.5, 40]` Hz that falls in the `20–40` Hz sub-band (noise/high-frequency content). |
| `qrs_prominence_median` | Median peak prominence of the detected QRS peaks. |
| `qrs_prominence_iqr` | Interquartile range of QRS peak prominences. |
| `qrs_detection_confidence` | Heuristic detector-confidence score: fraction of plausible consecutive RR gaps, scaled down further if fewer than 8 beats were detected. |
| `valid_beat_fraction` | Fraction of candidate beats correlated closely enough with the chosen representative template (0 if no valid template was found). |
| `valid_rr_fraction` | Fraction of all consecutive peak-to-peak gaps that passed the plausibility filter (`n_valid_rr / (n_qrs - 1)`). |

## Group 2 — Representative-beat morphology (16)

All computed from the single representative beat waveform described above, resampled to a fixed
length with the R-peak at a fixed index within it.

| Feature | Description |
|---|---|
| `beat_energy` | Sum of squared amplitude of the representative beat. |
| `beat_peak_to_peak` | `max − min` amplitude of the representative beat. |
| `beat_r_amplitude` | Peak absolute amplitude in a small window around the R-peak index. |
| `beat_qrs_width_s` | Width (seconds) of the QRS complex at half the R-peak's amplitude. |
| `beat_p_wave_energy` | Mean squared amplitude of the region just before the R-peak (P-wave region). |
| `beat_t_wave_energy` | Mean squared amplitude of the region just after the R-peak (T-wave region). |
| `beat_pt_energy_ratio` | `P-wave energy / (T-wave energy + eps)` — clinically relevant since AF is characterized by absent/fibrillatory P-waves. |
| `beat_fft_c1` … `beat_fft_c8` | Magnitudes of the first 8 non-DC FFT coefficients of the beat waveform — a compact spectral fingerprint of beat shape. |
| `beat_corr_variability` | Standard deviation, across all candidate beats, of each candidate's correlation with the chosen template — how consistent the heartbeat shape is across the recording. |

## Group 3 — Full-signal statistics & spectral (24)

All computed directly on the full 30-second filtered/normalized signal `x`, plus its periodogram
(power spectrum restricted to `[0.5, 40]` Hz, `total_power` = its sum).

| Feature | Description |
|---|---|
| `sig_mean` | Mean amplitude of `x`. |
| `sig_std` | Standard deviation of `x`. |
| `sig_skew` | Skewness of `x`. |
| `sig_kurtosis` | Kurtosis of `x`. |
| `sig_range` | `max − min` of `x`. |
| `sig_zero_crossing_rate` | Fraction of samples where the sign of `x` changes. |
| `sig_hjorth_mobility` | Hjorth mobility of `x` (a frequency-content proxy). |
| `sig_hjorth_complexity` | Hjorth complexity of `x` (a waveform-shape-complexity proxy). |
| `sig_sampen` | Sample entropy of `x`, computed on an 8×-downsampled (~32 Hz-equivalent) copy to keep the O(N²) cost bounded. |
| `sig_dominant_freq` | Frequency (Hz) of peak power in `[0.5, 40]` Hz. |
| `sig_spectral_entropy` | Shannon entropy of the normalized power spectrum in `[0.5, 40]` Hz, normalized to `[0, 1]`. |
| `sig_total_power` | Total spectral power in `[0.5, 40]` Hz. |
| `band_power_0p5_4`, `band_power_4_8`, `band_power_8_12`, `band_power_12_20`, `band_power_20_40` | Fraction of total power in each of 5 fixed frequency bands (Hz). |
| `mra_energy_0p5_1`, `mra_energy_1_2`, `mra_energy_2_4`, `mra_energy_4_8`, `mra_energy_8_16` | "Multi-resolution" energy in 5 octave-ish bands (Hz), each as a fraction of `x`'s total variance, from successive Butterworth band-pass filters (a filter-bank stand-in for a true wavelet decomposition). |
| `sig_thresh_crossing_low` | Number of times `x` crosses a threshold of `0.5 * std(x)`. |
| `sig_thresh_crossing_high` | Number of times `x` crosses a threshold of `1.5 * std(x)`. |
