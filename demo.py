import numpy as np
import matplotlib.pyplot as plt


f_sig = 5.0
duration = 1.0
t_fine = np.linspace(0, duration, 10000, endpoint=False)
x_fine = np.sin(2 * np.pi * f_sig * t_fine)

def plot_sampling_case(fs, title):

    n = np.arange(0, duration, 1.0 / fs)
    x_samp = np.sin(2 * np.pi * f_sig * n)

    f_alias = abs(((f_sig + fs / 2) % fs) - fs / 2)

    plt.figure(figsize=(9, 4))
    plt.plot(t_fine, x_fine, label=f"True signal ({f_sig} Hz)", alpha=0.7)
    plt.stem(n, x_samp, linefmt="C1-", markerfmt="C1o", basefmt=" ", label=f"Samples (fs={fs} Hz)")

    if fs < 2 * f_sig:
        x_alias = np.sin(2 * np.pi * f_alias * t_fine)
        plt.plot(t_fine, x_alias, "--", label=f"Apparent aliased wave (~{f_alias:.1f} Hz)")

    plt.title(f"{title} | Nyquist limit = {2*f_sig} Hz")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.xlim(0, 0.6)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


plot_sampling_case(25.0, "Above Nyquist (No Aliasing)")

plot_sampling_case(7.0, "Below Nyquist (Aliasing Happens)")

def plot_fft(fs, label):
    n = np.arange(0, duration, 1.0 / fs)
    x = np.sin(2 * np.pi * f_sig * n)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mag = np.abs(np.fft.rfft(x)) / len(x)

    plt.figure(figsize=(8, 3.5))
    plt.stem(freqs, mag, basefmt=" ")
    plt.title(f"FFT Magnitude ({label}, fs={fs} Hz)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized Amplitude")
    plt.xlim(0, fs / 2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

plot_fft(25.0, "Healthy")
plot_fft(7.0, "Aliased")