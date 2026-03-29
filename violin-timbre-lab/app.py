from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


st.set_page_config(page_title="Violin Timbre Lab", layout="wide")


SAMPLE_RATE = 44_100
DEFAULT_DURATION = 1.6
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
REFERENCE_NOTES = {"G3": 55, "D4": 62, "A4": 69, "E5": 76}
INSTRUMENT_MODELS = {
    "Sample-derived violin": {
        "profile": np.array([1.0, 0.3725, 0.2861, 0.1491, 0.0708, 0.0347, 0.1678, 0.0364]),
        "vibrato_hz": 5.3,
        "vibrato_cents": 2.2,
        "noise": 0.014,
        "brightness": 1.0,
        "caption": "Derived from the local `assets/violin-example.wav` sample.",
    },
    "Warm bowed string": {
        "profile": np.array([1.0, 0.41, 0.24, 0.18, 0.11, 0.08, 0.05, 0.03]),
        "vibrato_hz": 4.8,
        "vibrato_cents": 2.8,
        "noise": 0.016,
        "brightness": 0.98,
        "caption": "A smoother bowed-string profile with gentler upper harmonics.",
    },
    "Bright brass contrast": {
        "profile": np.array([1.0, 0.18, 0.62, 0.15, 0.36, 0.12, 0.24, 0.08]),
        "vibrato_hz": 0.0,
        "vibrato_cents": 0.0,
        "noise": 0.004,
        "brightness": 1.06,
        "caption": "A contrasting profile to show how a different overtone recipe changes tone color.",
    },
    "Pure tone baseline": {
        "profile": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "vibrato_hz": 0.0,
        "vibrato_cents": 0.0,
        "noise": 0.0,
        "brightness": 1.0,
        "caption": "A single frequency with no extra overtones.",
    },
}


def apply_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --paper: #f8f4ec;
            --ink: #1f2933;
            --accent: #a64b2a;
            --accent-soft: #ead7c8;
            --panel: #fffdf8;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(232, 196, 160, 0.22), transparent 30%),
                linear-gradient(180deg, var(--paper) 0%, #f2ede3 100%);
            color: var(--ink);
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 253, 248, 0.75);
            border: 1px solid rgba(166, 75, 42, 0.14);
            border-radius: 14px;
            padding: 0.6rem 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def midi_to_freq(midi_note: int) -> float:
    return 440.0 * (2 ** ((midi_note - 69) / 12))


def normalize(signal: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(signal))
    if peak == 0:
        return signal
    return signal / peak


def write_audio(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> io.BytesIO:
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, (normalize(signal) * 32767).astype(np.int16))
    buffer.seek(0)
    return buffer


def bowed_noise(length: int, sample_rate: int, amount: float) -> np.ndarray:
    if amount <= 0:
        return np.zeros(length)

    noise = np.random.randn(length)
    band = butter(3, [900 / (sample_rate / 2), 4500 / (sample_rate / 2)], btype="bandpass", output="sos")
    return amount * normalize(sosfilt(band, noise))


def synthesize_violin_tone(
    fundamental_hz: float,
    profile: np.ndarray,
    duration: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    vibrato_hz: float,
    vibrato_depth_cents: float,
    noise_amount: float,
    brightness: float,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.zeros_like(t)
    vibrato_ratio = np.ones_like(t)

    if vibrato_hz > 0 and vibrato_depth_cents > 0:
        vibrato_ratio = 2 ** ((vibrato_depth_cents / 1200.0) * np.sin(2 * np.pi * vibrato_hz * t))

    for index, amplitude in enumerate(profile, start=1):
        partial_frequency = fundamental_hz * index * vibrato_ratio
        phase = 2 * np.pi * np.cumsum(partial_frequency) / sample_rate
        signal += amplitude * (brightness / (index ** 0.12)) * np.sin(phase)

    attack = min(len(t), int(sample_rate * 0.04))
    release = min(len(t), int(sample_rate * 0.12))
    envelope = np.ones_like(t)
    if attack > 0:
        envelope[:attack] = np.linspace(0.0, 1.0, attack)
    if release > 0:
        envelope[-release:] = np.linspace(1.0, 0.0, release)

    signal += bowed_noise(len(t), sample_rate, noise_amount) * np.clip(envelope ** 0.7, 0.0, 1.0)
    return t, normalize(signal * envelope)


def synthesize_pure_tone(fundamental_hz: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return t, np.sin(2 * np.pi * fundamental_hz * t)


def harmonic_spectrum(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.rfft(signal * np.hanning(len(signal)))
    freqs = np.fft.rfftfreq(len(signal), d=1 / SAMPLE_RATE)
    magnitudes = np.abs(spectrum)
    return freqs, magnitudes


def draw_waveform_comparison(
    pure_time: np.ndarray,
    pure_signal: np.ndarray,
    violin_time: np.ndarray,
    violin_signal: np.ndarray,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    zoom = min(1200, len(pure_time))
    axes[0].plot(pure_time[:zoom], pure_signal[:zoom], color="#406e8e", linewidth=2)
    axes[0].set_title("Pure tone: one frequency, smooth waveform")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(violin_time[:zoom], violin_signal[:zoom], color="#a64b2a", linewidth=2)
    axes[1].set_title("Violin-like tone: the same note with a richer shape")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def draw_harmonic_profile(profile: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(1, len(profile) + 1), profile, color="#c98a2e")
    ax.set_xlabel("Harmonic number")
    ax.set_ylabel("Relative strength")
    ax.set_title("Harmonic fingerprint")
    ax.set_ylim(0, max(1.05, float(np.max(profile)) + 0.05))
    fig.tight_layout()
    return fig


def draw_spectrum(signal: np.ndarray) -> plt.Figure:
    freqs, mags = harmonic_spectrum(signal)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, mags, color="#406e8e")
    ax.set_xlim(0, 5000)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Spectrum of the synthesized note")
    fig.tight_layout()
    return fig


def draw_fourier_build(fundamental_hz: float, profile: np.ndarray, harmonic_limit: int) -> plt.Figure:
    duration = 0.02
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    cumulative = np.zeros_like(t)

    for index, amplitude in enumerate(profile[:harmonic_limit], start=1):
        component = amplitude * np.sin(2 * np.pi * fundamental_hz * index * t)
        cumulative += component
        axes[0].plot(t, component + (harmonic_limit - index) * 1.35, linewidth=1.7, label=f"H{index}")

    axes[0].set_title("Individual harmonics stacked as layers")
    axes[0].set_ylabel("Offset amplitude")
    axes[0].set_yticks([])
    axes[0].grid(alpha=0.15)

    axes[1].plot(t, normalize(cumulative), color="#a64b2a", linewidth=2.4, label="Combined waveform")
    axes[1].plot(
        t,
        np.sin(2 * np.pi * fundamental_hz * t),
        color="#406e8e",
        linewidth=1.4,
        alpha=0.75,
        label="Pure fundamental",
    )
    axes[1].set_title("Fourier build: all harmonics added at the same time")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    return fig


def draw_partial_contribution_heatmap(fundamental_hz: float, profile: np.ndarray, harmonic_limit: int) -> plt.Figure:
    duration = 0.02
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    rows = [
        amplitude * np.sin(2 * np.pi * fundamental_hz * index * t)
        for index, amplitude in enumerate(profile[:harmonic_limit], start=1)
    ]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    image = ax.imshow(
        np.array(rows),
        aspect="auto",
        cmap="coolwarm",
        extent=[t[0], t[-1], harmonic_limit + 0.5, 0.5],
    )
    ax.set_title("Each row shows one harmonic pushing the waveform over time")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Harmonic number")
    fig.colorbar(image, ax=ax, label="Amplitude")
    fig.tight_layout()
    return fig


def render_glossary() -> None:
    st.markdown("### Key ideas")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Harmonic**  
            A frequency at an exact whole-number multiple of the fundamental. If the note is 440 Hz, the second harmonic is 880 Hz.

            **Overtone**  
            Any frequency above the fundamental. In this app the first overtone is the second harmonic.
            """
        )
    with col2:
        st.markdown(
            """
            **Spectrum**  
            A view of how much energy the sound has at each frequency, like a fingerprint of tone color.

            **Fourier build**  
            The idea that a complex sound can be built by summing simple sine waves sample by sample.
            """
        )


def main() -> None:
    apply_style()
    asset_path = Path(__file__).parent / "assets" / "violin-example.wav"

    if "selected_preset" not in st.session_state:
        st.session_state.selected_preset = "Sample-derived violin"
    if "harmonic_count" not in st.session_state:
        st.session_state.harmonic_count = 8
    if "harmonic_profile" not in st.session_state:
        st.session_state.harmonic_profile = INSTRUMENT_MODELS[st.session_state.selected_preset]["profile"].copy()

    st.title("Violin Timbre Lab")
    st.markdown(
        """
        A violin does not feel violin-like because of pitch alone. It feels violin-like because the fundamental
        arrives with a particular pattern of upper harmonics, a little motion, and the grain of a bowed attack.
        """
    )

    with st.sidebar:
        st.header("Tone controls")
        preset_name = st.selectbox("Preset", list(INSTRUMENT_MODELS.keys()), key="selected_preset")
        preset = INSTRUMENT_MODELS[preset_name]
        if st.button("Load preset", use_container_width=True):
            st.session_state.harmonic_profile = preset["profile"].copy()
            st.session_state.harmonic_count = len(preset["profile"])
        reference_note = st.selectbox("Reference note", list(REFERENCE_NOTES.keys()), index=2)
        harmonic_count = st.slider("Visible harmonics", 4, 8, st.session_state.harmonic_count, key="harmonic_count")
        with st.form("harmonic_form"):
            updated_values = []
            active_profile = st.session_state.harmonic_profile
            for index in range(harmonic_count):
                default_value = float(active_profile[index]) if index < len(active_profile) else 0.0
                updated_values.append(
                    st.slider(
                        f"Harmonic {index + 1}",
                        min_value=0.0,
                        max_value=1.0,
                        value=default_value,
                        step=0.01,
                    )
                )
            submitted = st.form_submit_button("Apply harmonic changes", use_container_width=True)
            if submitted:
                st.session_state.harmonic_profile = np.array(updated_values, dtype=float)

        profile = np.array(st.session_state.harmonic_profile[:harmonic_count], dtype=float)
        profile[0] = max(profile[0], 0.2)
        st.caption(preset["caption"])
        if asset_path.exists() and preset_name == "Sample-derived violin":
            st.caption("Local sample asset found in `assets/violin-example.wav`.")

    root_frequency = midi_to_freq(REFERENCE_NOTES[reference_note])
    pure_time, pure_tone = synthesize_pure_tone(root_frequency, DEFAULT_DURATION)
    violin_time, violin_tone = synthesize_violin_tone(
        root_frequency,
        profile,
        DEFAULT_DURATION,
        vibrato_hz=float(preset["vibrato_hz"]),
        vibrato_depth_cents=float(preset["vibrato_cents"]),
        noise_amount=float(preset["noise"]),
        brightness=float(preset["brightness"]),
    )

    render_glossary()

    st.markdown("## Hear the difference")
    st.info(
        f"Both examples below play `{reference_note}` at `{root_frequency:.2f}` Hz. The pitch is identical; the tone color changes because the violin-like version carries extra harmonics, light bow noise, and subtle vibrato."
    )
    st.pyplot(draw_waveform_comparison(pure_time, pure_tone, violin_time, violin_tone))
    audio_a, audio_b = st.columns(2)
    with audio_a:
        st.audio(write_audio(pure_tone), format="audio/wav")
        st.caption("Pure tone: one frequency, almost no internal texture.")
    with audio_b:
        st.audio(write_audio(violin_tone), format="audio/wav")
        st.caption("Violin-like tone: same pitch, richer overtone recipe.")

    st.markdown("## Inspect the harmonic fingerprint")
    st.info(
        "A harmonic fingerprint is the relative strength of each harmonic. Small changes in that recipe can make the same note feel bright, hollow, nasal, warm, or bowed."
    )
    chart_col, spectrum_col = st.columns(2)
    with chart_col:
        st.pyplot(draw_harmonic_profile(profile))
    with spectrum_col:
        st.pyplot(draw_spectrum(violin_tone))

    rows = [
        {
            "Harmonic": index,
            "Frequency (Hz)": round(root_frequency * index, 2),
            "Relative strength": round(float(strength), 3),
        }
        for index, strength in enumerate(profile, start=1)
    ]
    st.dataframe(rows, use_container_width=True)

    st.markdown("## See the Fourier build")
    st.info(
        "The Fourier build is the central move: the violin-like waveform is not a different kind of signal, just many simple sine waves added together at once."
    )
    fourier_limit = st.slider(
        "How many harmonics to include in the build",
        min_value=1,
        max_value=len(profile),
        value=min(5, len(profile)),
    )
    build_a, build_b = st.columns(2)
    with build_a:
        st.pyplot(draw_fourier_build(root_frequency, profile, fourier_limit))
    with build_b:
        st.pyplot(draw_partial_contribution_heatmap(root_frequency, profile, fourier_limit))

    st.caption(
        "Upload-based profile extraction is intentionally not part of the main app yet. The repo keeps that idea archived until it can be rebuilt as a polished teaching feature."
    )


if __name__ == "__main__":
    main()
