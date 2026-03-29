import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.io import wavfile
import librosa
import io

# ---------------------------------------------------
# SETTINGS
# ---------------------------------------------------

st.set_page_config(page_title="Instrument Harmonic Analyzer", layout="wide")

MAX_HARMONICS = 15
FFT_PADDING_FACTOR = 4


# ---------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------

def freq_to_note(freq):
    if freq <= 0:
        return "N/A"

    midi = round(69 + 12 * np.log2(freq / 440))
    names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    octave = (midi // 12) - 1

    return f"{names[midi % 12]}{octave}"


# ---------------------------------------------------
# BETTER FUNDAMENTAL DETECTION (YIN)
# ---------------------------------------------------

def estimate_fundamental(y, sr):

    f0 = librosa.yin(
        y,
        fmin=80,
        fmax=1200,
        sr=sr
    )

    f0 = f0[~np.isnan(f0)]

    if len(f0) == 0:
        return None

    return float(np.median(f0))


# ---------------------------------------------------
# RESEARCH-GRADE FFT + PARTIAL EXTRACTION
# ---------------------------------------------------

def advanced_fft_analysis(y, sr):

    # Window
    window = np.hanning(len(y))
    y_win = y * window

    # Zero padding
    N = len(y_win)
    N_fft = FFT_PADDING_FACTOR * N

    fft = np.fft.rfft(y_win, n=N_fft)
    freqs = np.fft.rfftfreq(N_fft, 1/sr)
    mags = np.abs(fft)

    # Fundamental via YIN
    fundamental = estimate_fundamental(y, sr)
    if fundamental is None:
        return None

    # Detect spectral peaks
    peaks, _ = find_peaks(mags, height=np.max(mags)*0.02)

    peak_freqs = freqs[peaks]
    peak_mags = mags[peaks]
    peak_phases = np.angle(fft[peaks])

    harmonic_freqs = []
    harmonic_amps = []
    harmonic_phases = []
    harmonic_numbers = []

    for n in range(1, MAX_HARMONICS+1):

        target = fundamental * n

        if len(peak_freqs) == 0:
            break

        idx = np.argmin(np.abs(peak_freqs - target))

        harmonic_numbers.append(n)
        harmonic_freqs.append(peak_freqs[idx])
        harmonic_amps.append(peak_mags[idx])
        harmonic_phases.append(peak_phases[idx])

    # Normalize amplitudes
    harmonic_amps = np.array(harmonic_amps)
    harmonic_amps = harmonic_amps / np.max(harmonic_amps)

    return (
        fundamental,
        np.array(harmonic_numbers),
        np.array(harmonic_freqs),
        harmonic_amps,
        np.array(harmonic_phases),
        freqs,
        mags
    )


# ---------------------------------------------------
# PHASE-ACCURATE RESYNTHESIS
# ---------------------------------------------------

def synthesize(sr, duration, freqs, amps, phases):

    t = np.linspace(0, duration, int(sr*duration), False)
    y = np.zeros_like(t)

    for f, a, p in zip(freqs, amps, phases):
        y += a * np.sin(2*np.pi*f*t + p)

    y /= np.max(np.abs(y))
    return y


# ---------------------------------------------------
# AUDIO WRITER
# ---------------------------------------------------

def write_audio(y, sr):

    buf = io.BytesIO()
    wavfile.write(buf, sr, (y*32767).astype(np.int16))
    buf.seek(0)
    return buf


# ---------------------------------------------------
# LOAD + CLEAN AUDIO
# ---------------------------------------------------

def load_audio(file):

    sr, y = wavfile.read(file)

    if y.ndim > 1:
        y = y.mean(axis=1)

    y = y.astype(np.float32)
    y /= np.max(np.abs(y))

    return sr, y


# ---------------------------------------------------
# UI
# ---------------------------------------------------

st.title("🎻 Instrument Harmonic Analyzer")

col1, col2 = st.columns(2)

file1 = col1.file_uploader("Upload Instrument 1", type=["wav"], key="inst1")
file2 = col2.file_uploader("Upload Instrument 2", type=["wav"], key="inst2")


# ---------------------------------------------------
# PROCESS FUNCTION
# ---------------------------------------------------

def process_file(file, label):

    sr, y = load_audio(file)

    # take center 1s snippet for stability
    mid = len(y)//2
    half = sr//2
    snippet = y[mid-half:mid+half]

    res = advanced_fft_analysis(snippet, sr)
    if not res:
        st.warning("Analysis failed")
        return

    fundamental, hnums, hfreqs, hamps, hphases, freqs, mags = res

    st.subheader(label)

    st.write(
        f"Estimated Fundamental: {fundamental:.2f} Hz "
        f"({freq_to_note(fundamental)})"
    )

    # ---------------------------------------------------
    # Spectrum Plot
    # ---------------------------------------------------

    fig, ax = plt.subplots()
    ax.plot(freqs, mags)
    ax.scatter(hfreqs, hamps*np.max(mags), color="red")
    ax.set_xlim(0, 3000)
    ax.set_title("Spectrum")
    st.pyplot(fig)

    # ---------------------------------------------------
    # Harmonic Fingerprint
    # ---------------------------------------------------

    fig2, ax2 = plt.subplots()
    ax2.bar(hnums, hamps)
    ax2.set_xlabel("Harmonic Number")
    ax2.set_ylabel("Relative Amplitude")
    st.pyplot(fig2)

    # ---------------------------------------------------
    # Fourier Decomposition
    # ---------------------------------------------------

    st.subheader("Fourier Decomposition")

    t = np.linspace(0, 0.02, int(sr*0.02), False)

    fig3, ax3 = plt.subplots()

    for n,f,a,p in zip(hnums, hfreqs, hamps, hphases):

        component = a * np.sin(2*np.pi*f*t + p)
        ax3.plot(t, component, alpha=0.5)

    st.pyplot(fig3)

    # ---------------------------------------------------
    # Spectrogram
    # ---------------------------------------------------

    st.subheader("Spectrogram")

    fig4, ax4 = plt.subplots()
    Pxx, freqs_s, bins, im = ax4.specgram(snippet, Fs=sr)
    ax4.set_ylim(0,3000)
    st.pyplot(fig4)

    # ---------------------------------------------------
    # Resynthesis
    # ---------------------------------------------------

    st.subheader("Phase-Accurate Resynthesis")

    y_synth = synthesize(sr, 1.0, hfreqs, hamps, hphases)

    st.audio(write_audio(y_synth, sr))


# ---------------------------------------------------
# RUN ANALYSIS
# ---------------------------------------------------

if file1:
    with col1:
        process_file(file1, "Instrument 1")

if file2:
    with col2:
        process_file(file2, "Instrument 2")