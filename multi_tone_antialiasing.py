import numpy as np
import matplotlib.pyplot as plt


f1, f2 = 5.0, 40.
fs = 50.0                
duration = 1.0

t_fine = np.linspace(0, duration, 10000, endpoint=False)
n = np.arange(0, duration, 1.0 / fs)

x_fine = np.sin(2 * np.pi * f1 * t_fine) + 0.7 * np.sin(2 * np.pi * f2 * t_fine)
x_samp = np.sin(2 * np.pi * f1 * n) + 0.7 * np.sin(2 * np.pi * f2 * n)

f_alias = abs(((f2 + fs / 2) % fs) - fs / 2)

# FFT helper
def compute_fft(sig, sample_rate):
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sample_rate)
    mag = np.abs(np.fft.rfft(sig)) / len(sig)
    return freqs, mag

freqs_raw, mag_raw = compute_fft(x_samp, fs)

cutoff = 20.0  # Below Nyquist (25 Hz)
fft_fine = np.fft.rfft(x_fine)
freqs_fine = np.fft.rfftfreq(len(x_fine), d=t_fine[1] - t_fine[0])
fft_fine[freqs_fine > cutoff] = 0
x_filtered_fine = np.fft.irfft(fft_fine, n=len(x_fine))

# Sample the filtered signal at fs = 50 Hz
x_filtered_samp = np.interp(n, t_fine, x_filtered_fine)
freqs_filt, mag_filt = compute_fft(x_filtered_samp, fs)

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))

#  Time domain (unfiltered)
axes[0, 0].plot(t_fine, x_fine, alpha=0.6, label="5 Hz + 40 Hz (true)")
axes[0, 0].stem(n, x_samp, linefmt="C1-", markerfmt="C1o", basefmt=" ", label="Sampled @ 50 Hz")
axes[0, 0].set_xlim(0, 0.4)
axes[0, 0].set_title("Without Anti-Aliasing Filter (Time)")
axes[0, 0].legend(fontsize=8)
axes[0, 0].grid(True, alpha=0.3)

# FFT (unfiltered : 10 Hz spike appears)
axes[0, 1].stem(freqs_raw, mag_raw, basefmt=" ")
axes[0, 1].set_xlim(0, fs / 2)
axes[0, 1].set_title(f"FFT Without Filter (40 Hz folds to {f_alias:.0f} Hz)")
axes[0, 1].set_xlabel("Frequency (Hz)")
axes[0, 1].grid(True, alpha=0.3)

# Time domain (filtered)
axes[1, 0].plot(t_fine, x_filtered_fine, label="After 20 Hz LPF")
axes[1, 0].stem(n, x_filtered_samp, linefmt="C1-", markerfmt="C1o", basefmt=" ", label="Sampled @ 50 Hz")
axes[1, 0].set_xlim(0, 0.4)
axes[1, 0].set_title("With Anti-Aliasing Filter (Time)")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(True, alpha=0.3)

#FFT (filtered : only 5 Hz remains)
axes[1, 1].stem(freqs_filt, mag_filt, basefmt=" ")
axes[1, 1].set_xlim(0, fs / 2)
axes[1, 1].set_title("FFT With Filter (Only 5 Hz Remains)")
axes[1, 1].set_xlabel("Frequency (Hz)")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/multitone_antialiasing.png", dpi=200, bbox_inches="tight")
plt.show()
