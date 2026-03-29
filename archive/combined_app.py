import io
import math

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


st.set_page_config(
    page_title="What Makes a Violin Sound Like a Violin?",
    layout="wide",
)


SAMPLE_RATE = 44_100
DEFAULT_DURATION = 1.6
DEFAULT_PROFILE = np.array([1.0, 0.45, 0.3, 0.2, 0.13, 0.08, 0.05, 0.03])
INSTRUMENT_MODELS = {
    "Violin": {
        # Derived from violin-example.wav (A4 sample) in this project.
        "profile": np.array([1.0, 0.3725, 0.2861, 0.1491, 0.0708, 0.0347, 0.1678, 0.0364]),
        "vibrato_hz": 5.3,
        "vibrato_cents": 2.0,
        "noise": 0.014,
        "brightness": 1.0,
    },
    "Trumpet": {
        "profile": np.array([1.0, 0.18, 0.62, 0.15, 0.36, 0.12, 0.24, 0.08]),
        "vibrato_hz": 0.0,
        "vibrato_cents": 0.0,
        "noise": 0.004,
        "brightness": 1.05,
    },
    "Clarinet": {
        "profile": np.array([1.0, 0.08, 0.54, 0.07, 0.32, 0.05, 0.21, 0.04]),
        "vibrato_hz": 0.0,
        "vibrato_cents": 0.0,
        "noise": 0.003,
        "brightness": 0.95,
    },
    "Pure tone": {
        "profile": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "vibrato_hz": 0.0,
        "vibrato_cents": 0.0,
        "noise": 0.0,
        "brightness": 1.0,
    },
}
INSTRUMENT_PROFILES = {
    name: model["profile"] for name, model in INSTRUMENT_MODELS.items()
}
VIOLIN_STRINGS = {
    "G3": 55,
    "D4": 62,
    "A4": 69,
    "E5": 76,
}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
RANGE_MIDI = list(range(55, 84))
NOTE_OPTIONS = [f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}" for m in RANGE_MIDI]
PRESET_PATTERNS = {
    "Open-string shimmer": ["G3", "D4", "A4", "E5", "A4", "D4", "G3", "D4"],
    "Tuning call": ["A4", "A4", "E5", "E5", "D5", "A4", "G4", "A4"],
    "Ascending echo": ["A4", "B4", "C#5", "E5", "C#5", "B4", "A4", "E5"],
    "Reich-style cell": ["E5", "F#5", "B4", "C#5", "D5", "F#5", "E5", "D5"],
    "Driving phase cell": ["E5", "F#5", "B4", "C#5", "E5", "D5", "F#5", "A4", "G4", "F#5"],
}


def midi_to_freq(midi_note: int) -> float:
    return 440.0 * (2 ** ((midi_note - 69) / 12))


def midi_to_note_name(midi_note: int) -> str:
    return f"{NOTE_NAMES[midi_note % 12]}{(midi_note // 12) - 1}"


def note_name_to_midi(name: str) -> int:
    pitch = name[:-1]
    octave = int(name[-1])
    return NOTE_NAMES.index(pitch) + (octave + 1) * 12


def parse_motif(text: str) -> list[str]:
    tokens = [token.strip().upper().replace("B#", "C").replace("E#", "F") for token in text.replace(",", " ").split()]
    parsed = []
    for token in tokens:
        if len(token) < 2:
            continue
        pitch = token[:-1]
        octave = token[-1]
        if pitch in NOTE_NAMES and octave.isdigit():
            parsed.append(f"{pitch}{octave}")
    return parsed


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
    shaped = sosfilt(band, noise)
    return amount * normalize(shaped)


def synthesize_violin_tone(
    fundamental_hz: float,
    profile: np.ndarray,
    duration: float,
    sample_rate: int = SAMPLE_RATE,
    vibrato_hz: float = 5.2,
    vibrato_depth_cents: float = 3.5,
    noise_amount: float = 0.018,
    brightness: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    vibrato_ratio = np.ones_like(t)
    if vibrato_hz > 0 and vibrato_depth_cents > 0:
        # Frequency variation must be integrated into phase; plugging f(t) directly into
        # sin(2*pi*f(t)*t) creates an exaggerated wobble.
        vibrato_ratio = 2 ** ((vibrato_depth_cents / 1200.0) * np.sin(2 * np.pi * vibrato_hz * t))
    signal = np.zeros_like(t)

    for index, amplitude in enumerate(profile, start=1):
        inst_freq = fundamental_hz * index * vibrato_ratio
        phase = 2 * np.pi * np.cumsum(inst_freq) / sample_rate

        # Violin timbre tends to keep meaningful upper partials without making them dominate.
        spectral_weight = brightness / (index ** 0.12)
        signal += amplitude * spectral_weight * np.sin(phase)

    attack = min(len(t), int(sample_rate * 0.04))
    release = min(len(t), int(sample_rate * 0.12))
    envelope = np.ones_like(t)
    if attack > 0:
        envelope[:attack] = np.linspace(0.0, 1.0, attack)
    if release > 0:
        envelope[-release:] = np.linspace(1.0, 0.0, release)

    bow_envelope = np.clip(envelope ** 0.7, 0.0, 1.0)
    signal = signal + bowed_noise(len(t), sample_rate, noise_amount) * bow_envelope
    return t, normalize(signal * envelope)


def synthesize_pure_tone(
    fundamental_hz: float,
    duration: float,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.sin(2 * np.pi * fundamental_hz * t)
    return t, normalize(signal)


def harmonic_spectrum(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.rfft(signal * np.hanning(len(signal)))
    freqs = np.fft.rfftfreq(len(signal), d=1 / sample_rate)
    magnitudes = np.abs(spectrum)
    return freqs, magnitudes


def build_reich_phase_loop(
    melody: list[str],
    profile: np.ndarray,
    instrument_model: dict,
    bpm: int,
    note_length_beats: float,
    phase_step_ms: int,
    repeats: int,
    voice_two_mix: float,
) -> tuple[np.ndarray, list[int], list[int], np.ndarray, np.ndarray, float, list[float]]:
    note_duration = 60.0 / bpm * note_length_beats
    primary_midis = []
    secondary_midis = []
    primary_onsets = []
    secondary_onsets = []
    cycle_shifts = []
    note_audio_cache: dict[int, np.ndarray] = {}
    melody_midis = [note_name_to_midi(note_name) for note_name in melody]

    for repeat_index in range(repeats):
        cycle_shift_seconds = (repeat_index * phase_step_ms) / 1000.0
        cycle_shifts.append(cycle_shift_seconds)
        cycle_start = repeat_index * len(melody_midis) * note_duration

        for note_index, midi_note in enumerate(melody_midis):
            primary_midi = midi_note
            secondary_midi = midi_note
            primary_midis.append(primary_midi)
            secondary_midis.append(secondary_midi)
            primary_onsets.append(cycle_start + note_index * note_duration)
            secondary_onsets.append(cycle_start + note_index * note_duration + cycle_shift_seconds)

            if midi_note not in note_audio_cache:
                _, tone = synthesize_violin_tone(
                    midi_to_freq(midi_note),
                    profile,
                    note_duration,
                    vibrato_hz=float(instrument_model["vibrato_hz"]),
                    vibrato_depth_cents=float(instrument_model["vibrato_cents"]),
                    noise_amount=float(instrument_model["noise"]),
                    brightness=float(instrument_model["brightness"]),
                )
                note_audio_cache[midi_note] = tone

    if not primary_midis:
        empty = np.array([])
        return empty, [], [], empty, empty, note_duration, cycle_shifts

    note_length_samples = len(next(iter(note_audio_cache.values())))
    total_duration = max(
        max(primary_onsets) + note_duration,
        max(secondary_onsets) + note_duration,
    )
    total_samples = int(total_duration * SAMPLE_RATE) + 1
    voice_one = np.zeros(total_samples)
    voice_two = np.zeros(total_samples)

    for midi_note, onset in zip(primary_midis, primary_onsets):
        start = int(onset * SAMPLE_RATE)
        tone = note_audio_cache[midi_note]
        voice_one[start:start + note_length_samples] += tone

    for midi_note, onset in zip(secondary_midis, secondary_onsets):
        start = int(onset * SAMPLE_RATE)
        tone = note_audio_cache[midi_note]
        voice_two[start:start + note_length_samples] += tone

    full_audio = normalize(voice_one + voice_two_mix * voice_two)
    return (
        full_audio,
        primary_midis,
        secondary_midis,
        np.array(primary_onsets),
        np.array(secondary_onsets),
        note_duration,
        cycle_shifts,
    )


def draw_waveform_comparison(
    pure_time: np.ndarray,
    pure_signal: np.ndarray,
    violin_time: np.ndarray,
    violin_signal: np.ndarray,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    zoom = min(1200, len(pure_time))
    axes[0].plot(pure_time[:zoom], pure_signal[:zoom], color="#4C78A8", linewidth=2)
    axes[0].set_title("Pure tone: one frequency, smooth waveform")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(violin_time[:zoom], violin_signal[:zoom], color="#C44E52", linewidth=2)
    axes[1].set_title("Synthetic violin tone: same note, richer harmonic shape")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def draw_harmonic_profile(profile: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(1, len(profile) + 1), profile, color="#D4A017")
    ax.set_xlabel("Harmonic number")
    ax.set_ylabel("Relative strength")
    ax.set_title("Harmonic fingerprint")
    ax.set_ylim(0, max(1.05, float(np.max(profile)) + 0.05))
    fig.tight_layout()
    return fig


def draw_spectrum(signal: np.ndarray) -> plt.Figure:
    freqs, mags = harmonic_spectrum(signal, SAMPLE_RATE)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, mags, color="#2A6F97")
    ax.set_xlim(0, 5000)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Spectrum of the synthesized violin note")
    fig.tight_layout()
    return fig


def draw_fourier_build(
    fundamental_hz: float,
    profile: np.ndarray,
    harmonic_limit: int,
    sample_rate: int = SAMPLE_RATE,
) -> plt.Figure:
    duration = 0.02
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    cumulative = np.zeros_like(t)

    for index, amplitude in enumerate(profile[:harmonic_limit], start=1):
        component = amplitude * np.sin(2 * np.pi * fundamental_hz * index * t)
        cumulative += component
        axes[0].plot(t, component + (harmonic_limit - index) * 1.4, linewidth=1.8, label=f"H{index}")

    axes[0].set_title("Individual harmonics stacked as separate layers")
    axes[0].set_ylabel("Offset amplitude")
    axes[0].set_yticks([])
    axes[0].grid(alpha=0.15)

    axes[1].plot(t, normalize(cumulative), color="#C44E52", linewidth=2.4, label="Cumulative sum")
    axes[1].plot(t, np.sin(2 * np.pi * fundamental_hz * t), color="#4C78A8", linewidth=1.4, alpha=0.7, label="Pure fundamental")
    axes[1].set_title("What happens when the harmonics are added sample-by-sample")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    return fig


def draw_partial_contribution_heatmap(
    fundamental_hz: float,
    profile: np.ndarray,
    harmonic_limit: int,
    sample_rate: int = SAMPLE_RATE,
) -> plt.Figure:
    duration = 0.02
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    layers = []
    for index, amplitude in enumerate(profile[:harmonic_limit], start=1):
        layers.append(amplitude * np.sin(2 * np.pi * fundamental_hz * index * t))

    data = np.array(layers)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    im = ax.imshow(
        data,
        aspect="auto",
        cmap="coolwarm",
        extent=[t[0], t[-1], harmonic_limit + 0.5, 0.5],
    )
    ax.set_title("Each row is one harmonic's contribution through time")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Harmonic number")
    fig.colorbar(im, ax=ax, label="Amplitude")
    fig.tight_layout()
    return fig


def draw_staff(
    primary_midis: list[int],
    secondary_midis: list[int],
    primary_onsets: np.ndarray,
    secondary_onsets: np.ndarray,
    note_duration: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_facecolor("#FBF7EF")
    primary_array = np.array(primary_midis)
    secondary_array = np.array(secondary_midis)

    xmax = max(
        float(np.max(primary_onsets)) if len(primary_onsets) else 0.0,
        float(np.max(secondary_onsets)) if len(secondary_onsets) else 0.0,
    ) / note_duration + 1.5

    for line in [64, 67, 71, 74, 77]:
        ax.hlines(line, -0.5, xmax, color="#444444", linewidth=1)

    primary_x = primary_onsets / note_duration
    secondary_x = secondary_onsets / note_duration
    ax.scatter(primary_x, primary_array, s=180, color="#1D3557", zorder=3)
    ax.vlines(primary_x + 0.12, primary_array, primary_array + 5, color="#1D3557", linewidth=1.5)

    ax.scatter(secondary_x, secondary_array, s=90, facecolors="none", edgecolors="#C44E52", zorder=3)
    ax.vlines(secondary_x - 0.1, secondary_array - 5, secondary_array, color="#C44E52", linewidth=1.0)

    for midi in set(primary_midis + secondary_midis):
        if midi < 64 or midi > 77:
            for x in primary_x[primary_array == midi]:
                ax.hlines(midi, x - 0.28, x + 0.28, color="#444444", linewidth=1)
            for x in secondary_x[secondary_array == midi]:
                ax.hlines(midi, x - 0.28, x + 0.28, color="#444444", linewidth=1)

    ax.set_xlim(-0.75, xmax)
    ax.set_ylim(57, 84)
    beat_positions = np.arange(0, math.ceil(xmax))
    ax.set_xticks(beat_positions)
    ax.set_xticklabels([str(int(value) + 1) for value in beat_positions])
    ax.set_yticks([])
    ax.set_title("Score view: the same melody slowly sliding out of sync")
    ax.set_xlabel("Note positions")
    fig.tight_layout()
    return fig


def draw_note_timeline(
    primary_midis: list[int],
    secondary_midis: list[int],
    primary_onsets: np.ndarray,
    secondary_onsets: np.ndarray,
    cycle_length: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.step(primary_onsets, primary_midis, where="post", linewidth=2.5, color="#1D3557", label="Voice 1")
    ax.step(secondary_onsets, secondary_midis, where="post", linewidth=2.0, color="#C44E52", label="Voice 2")
    ax.scatter(primary_onsets, primary_midis, color="#1D3557", s=36)
    ax.scatter(secondary_onsets, secondary_midis, color="#C44E52", s=24)
    if cycle_length > 0:
        for boundary in np.arange(cycle_length, max(np.max(primary_onsets), np.max(secondary_onsets)) + cycle_length, cycle_length):
            ax.axvline(boundary, color="#999999", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_ylabel("MIDI pitch")
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Two identical lines with gradually different entrances")
    ax.legend()
    fig.tight_layout()
    return fig


def draw_phase_gap(cycle_shifts: list[float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cycle_numbers = np.arange(1, len(cycle_shifts) + 1)
    ax.plot(cycle_numbers, np.array(cycle_shifts) * 1000, marker="o", color="#C44E52", linewidth=2.2)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Voice 2 delay (ms)")
    ax.set_title("How far the second violin has drifted")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


st.title("What Makes a Violin Sound Like a Violin?")
st.markdown(
    """
The note is only the starting point. A violin sounds like a violin because the
fundamental frequency is joined by a distinct stack of harmonic overtones, plus
small pitch motion and bow-shaped dynamics. This app lets you define that
harmonic fingerprint and then hear what happens when the same violin-like tone
is used inside a looping phase piece.
"""
)


with st.sidebar:
    st.header("Violin Fingerprint")
    root_choice = st.selectbox("Reference note", list(VIOLIN_STRINGS.keys()), index=2)
    root_midi = VIOLIN_STRINGS[root_choice]
    root_frequency = midi_to_freq(root_midi)

    if "instrument_profile_name" not in st.session_state:
        st.session_state.instrument_profile_name = "Violin"
    if "harmonic_count" not in st.session_state:
        st.session_state.harmonic_count = 8
    for index, value in enumerate(INSTRUMENT_PROFILES[st.session_state.instrument_profile_name], start=1):
        st.session_state.setdefault(f"harmonic_{index}", float(value))

    preset_col, apply_col = st.columns([1.5, 1])
    with preset_col:
        selected_profile_name = st.selectbox(
            "Instrument preset",
            list(INSTRUMENT_PROFILES.keys()),
            index=list(INSTRUMENT_PROFILES.keys()).index(st.session_state.instrument_profile_name),
        )
    with apply_col:
        st.write("")
        if st.button("Apply preset", use_container_width=True):
            st.session_state.instrument_profile_name = selected_profile_name
            preset_values = INSTRUMENT_PROFILES[selected_profile_name]
            st.session_state.harmonic_count = len(preset_values)
            for index, value in enumerate(preset_values, start=1):
                st.session_state[f"harmonic_{index}"] = float(value)

    harmonic_count = st.slider(
        "Visible harmonics",
        min_value=4,
        max_value=8,
        value=st.session_state.harmonic_count,
        key="harmonic_count",
    )
    harmonic_values = []
    for index in range(harmonic_count):
        harmonic_values.append(
            st.slider(
                f"Harmonic {index + 1}",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get(f"harmonic_{index + 1}", DEFAULT_PROFILE[index])),
                step=0.01,
                key=f"harmonic_{index + 1}",
            )
        )
    harmonic_profile = np.array(harmonic_values, dtype=float)
    harmonic_profile[0] = max(harmonic_profile[0], 0.2)
    selected_model = INSTRUMENT_MODELS[st.session_state.instrument_profile_name]


pure_time, pure_tone = synthesize_pure_tone(root_frequency, DEFAULT_DURATION)
violin_time, violin_tone = synthesize_violin_tone(
    root_frequency,
    harmonic_profile,
    DEFAULT_DURATION,
    vibrato_hz=float(selected_model["vibrato_hz"]),
    vibrato_depth_cents=float(selected_model["vibrato_cents"]),
    noise_amount=float(selected_model["noise"]),
    brightness=float(selected_model["brightness"]),
)

tab1, tab2 = st.tabs(["Violin Timbre Lab", "Violin Phase Loop"])


with tab1:
    st.subheader("Hear the difference first")
    st.info(
        f"A note has both pitch and tone color. Here, both examples are `{root_choice}` at "
        f"`{root_frequency:.2f} Hz`, but the pure tone contains only one frequency while the "
        "synthetic instrument contains that frequency plus overtones, light bow noise, and subtle pitch motion."
    )
    st.pyplot(draw_waveform_comparison(pure_time, pure_tone, violin_time, violin_tone))
    audio_col_a, audio_col_b = st.columns(2)
    with audio_col_a:
        st.audio(write_audio(pure_tone), format="audio/wav")
        st.caption("Pure tone: one sine wave, no extra color.")
    with audio_col_b:
        st.audio(write_audio(violin_tone), format="audio/wav")
        st.caption("Synthetic instrument tone: the same note with a richer overtone profile.")

    st.subheader("Inspect the harmonic fingerprint")
    st.info(
        "A harmonic fingerprint is just the recipe for how strong each overtone is. "
        "The first harmonic is the fundamental itself. The second harmonic is 2 times the frequency, "
        "the third is 3 times the frequency, and so on."
    )
    st.pyplot(draw_harmonic_profile(harmonic_profile))
    st.pyplot(draw_spectrum(violin_tone))

    rows = []
    for index, strength in enumerate(harmonic_profile, start=1):
        rows.append(
            {
                "Harmonic": index,
                "Frequency (Hz)": round(root_frequency * index, 2),
                "Relative strength": round(float(strength), 3),
            }
        )
    st.dataframe(rows, use_container_width=True)

    st.info(
        "If you want a fast intuition: raising the 2nd to 5th harmonics usually makes the sound "
        "less like a pure whistle and more like a played instrument."
    )
    if st.session_state.instrument_profile_name == "Violin":
        st.caption("The violin preset is derived from `violin-example.wav` in this project.")

    st.subheader("See the Fourier build")
    st.info(
        "This is the key idea behind the app. A complex sound can be built by adding simple sine waves together. "
        "The layers below are not happening one after another; they are all happening at the same time, and the waveform "
        "you hear is their sum."
    )
    fourier_limit = st.slider(
        "How many harmonics to include in the build",
        min_value=1,
        max_value=len(harmonic_profile),
        value=min(5, len(harmonic_profile)),
    )
    fourier_col_a, fourier_col_b = st.columns(2)
    with fourier_col_a:
        st.pyplot(draw_fourier_build(root_frequency, harmonic_profile, fourier_limit))
    with fourier_col_b:
        st.pyplot(draw_partial_contribution_heatmap(root_frequency, harmonic_profile, fourier_limit))

    st.caption(
        "Top: the separate sine layers. Bottom: the combined waveform. In the heatmap, "
        "red and blue show where each partial is pushing the air up or down."
    )


with tab2:
    st.subheader("Build a Reich-style violin phase from the same violin timbre")
    st.info(
        "Quick vocabulary: a motif is the short note pattern that keeps repeating. "
        "A cycle is one full pass through that motif. Phasing means the second voice starts "
        "each cycle slightly later, so the two identical lines slowly drift out of sync."
    )

    if "motif_text" not in st.session_state:
        st.session_state.motif_text = " ".join(PRESET_PATTERNS["Driving phase cell"])
    if "motif_preset_name" not in st.session_state:
        st.session_state.motif_preset_name = "Driving phase cell"

    preset_name = st.selectbox(
        "Motif preset",
        list(PRESET_PATTERNS.keys()),
        index=list(PRESET_PATTERNS.keys()).index(st.session_state.motif_preset_name),
        help="This fills the motif editor with a ready-made repeating note cell.",
    )
    if preset_name != st.session_state.motif_preset_name:
        st.session_state.motif_preset_name = preset_name
        st.session_state.motif_text = " ".join(PRESET_PATTERNS[preset_name])

    st.info(
        "You can keep the preset as-is or edit the notes directly. Use note names separated by spaces, "
        "for example: `E5 F#5 B4 C#5 D5 F#5 E5 D5`. Shorter motifs usually create clearer phasing."
    )

    motif_text = st.text_input(
        "Motif notes",
        key="motif_text",
        help="Use note names separated by spaces or commas, for example: E5 F#5 B4 C#5 D5 F#5 E5 D5",
    )
    selected_melody = parse_motif(motif_text)
    if len(selected_melody) < 2:
        st.warning("Enter at least two valid notes such as `E5 F#5 B4 C#5`.")
        st.stop()

    st.info(
        "What the controls do: tempo changes how fast the notes go by, cycle repeats controls how many times the motif comes back, "
        "beats per note changes note length, added delay per cycle controls how fast the phase drift grows, and Voice 2 mix controls "
        "how audible the second violin is in the blend."
    )

    controls_a, controls_b, controls_c = st.columns(3)
    with controls_a:
        bpm = st.slider("Tempo (BPM)", min_value=80, max_value=240, value=200)
        repeats = st.slider("Cycle repeats", min_value=2, max_value=8, value=5)
    with controls_b:
        note_length_beats = st.select_slider("Beats per note", options=[0.5, 1.0, 1.5, 2.0], value=1.0)
        phase_step_ms = st.slider("Added delay per cycle (ms)", min_value=0, max_value=180, value=35)
    with controls_c:
        voice_two_mix = st.slider("Voice 2 mix", min_value=0.0, max_value=1.0, value=0.85, step=0.05)
        total_phase = (repeats - 1) * phase_step_ms
        st.metric("Final cumulative shift", f"{total_phase} ms")

    loop_audio, primary_midis, secondary_midis, primary_onsets, secondary_onsets, note_duration, cycle_shifts = build_reich_phase_loop(
        selected_melody,
        harmonic_profile,
        selected_model,
        bpm,
        note_length_beats,
        phase_step_ms,
        repeats,
        voice_two_mix,
    )

    st.audio(write_audio(loop_audio), format="audio/wav")
    st.caption("Listen for the moment where the two identical lines stop feeling locked together and start producing new rhythmic patterns.")
    score_col, timeline_col = st.columns(2)
    with score_col:
        st.pyplot(draw_staff(primary_midis, secondary_midis, primary_onsets, secondary_onsets, note_duration))
    with timeline_col:
        st.pyplot(draw_note_timeline(primary_midis, secondary_midis, primary_onsets, secondary_onsets, len(selected_melody) * note_duration))

    motif_summary = [
        {
            "Step": step + 1,
            "Motif note": midi_to_note_name(primary),
        }
        for step, primary in enumerate(primary_midis[: len(selected_melody)])
    ]
    cycle_summary = [
        {
            "Cycle": cycle_index + 1,
            "Voice 2 delay": f"{round(shift * 1000)} ms",
        }
        for cycle_index, shift in enumerate(cycle_shifts)
    ]
    process_col, summary_col_a, summary_col_b = st.columns([1.1, 1, 1])
    with process_col:
        st.pyplot(draw_phase_gap(cycle_shifts))
    process_note = (
        f"Each cycle lasts {len(selected_melody) * note_duration:.2f} seconds. "
        "Dashed lines in the timeline mark cycle boundaries."
    )
    st.info(process_note)
    with summary_col_a:
        st.dataframe(motif_summary, use_container_width=True)
    with summary_col_b:
        st.dataframe(cycle_summary, use_container_width=True)

    st.info(
        "What stays fixed here is the instrument color and the note pattern. What changes is timing alone. "
        "That is why this section is a phase piece rather than a melody generator."
    )
