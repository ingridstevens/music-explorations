from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


st.set_page_config(page_title="Violin Phase", layout="wide")


SAMPLE_RATE = 44_100
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
VIOLIN_MODEL = {
    "profile": np.array([1.0, 0.3725, 0.2861, 0.1491, 0.0708, 0.0347, 0.1678, 0.0364]),
    "vibrato_hz": 5.3,
    "vibrato_cents": 2.2,
    "noise": 0.014,
    "brightness": 1.0,
}
PRESET_MOTIFS = {
    "Cathedral arc": ["E5", "F#5", "B4", "C#5", "D5", "F#5", "E5", "D5"],
    "Open-string weave": ["A4", "E5", "D5", "A4", "B4", "E5", "D5", "B4"],
    "Suspended spiral": ["E5", "G5", "F#5", "D5", "E5", "B4", "C#5", "D5"],
    "Driving lattice": ["E5", "F#5", "B4", "C#5", "E5", "D5", "F#5", "A4", "G4", "F#5"],
}


def apply_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --paper: #f6f1e7;
            --ink: #1d2731;
            --accent: #8a3b12;
            --panel: rgba(255, 251, 243, 0.8);
        }
        .stApp {
            background:
                radial-gradient(circle at 15% 15%, rgba(208, 163, 91, 0.20), transparent 26%),
                linear-gradient(180deg, #f7f2e8 0%, #ece4d7 100%);
            color: var(--ink);
        }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid rgba(138, 59, 18, 0.15);
            border-radius: 14px;
            padding: 0.6rem 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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
    return amount * normalize(sosfilt(band, noise))


def synthesize_violin_tone(
    fundamental_hz: float,
    duration: float,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    profile = VIOLIN_MODEL["profile"]
    vibrato_hz = float(VIOLIN_MODEL["vibrato_hz"])
    vibrato_depth_cents = float(VIOLIN_MODEL["vibrato_cents"])
    noise_amount = float(VIOLIN_MODEL["noise"])
    brightness = float(VIOLIN_MODEL["brightness"])
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.zeros_like(t)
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
    return normalize(signal * envelope)


def build_phase_loop(
    melody: list[str],
    bpm: int,
    note_length_beats: float,
    phase_step_ms: int,
    repeats: int,
    voice_two_mix: float,
) -> tuple[np.ndarray, list[int], list[int], np.ndarray, np.ndarray, float, list[float]]:
    note_duration = 60.0 / bpm * note_length_beats
    melody_midis = [note_name_to_midi(note_name) for note_name in melody]
    note_audio_cache: dict[int, np.ndarray] = {}
    primary_midis: list[int] = []
    secondary_midis: list[int] = []
    primary_onsets: list[float] = []
    secondary_onsets: list[float] = []
    cycle_shifts: list[float] = []

    for repeat_index in range(repeats):
        cycle_shift_seconds = (repeat_index * phase_step_ms) / 1000.0
        cycle_shifts.append(cycle_shift_seconds)
        cycle_start = repeat_index * len(melody_midis) * note_duration

        for note_index, midi_note in enumerate(melody_midis):
            primary_midis.append(midi_note)
            secondary_midis.append(midi_note)
            primary_onsets.append(cycle_start + note_index * note_duration)
            secondary_onsets.append(cycle_start + note_index * note_duration + cycle_shift_seconds)

            if midi_note not in note_audio_cache:
                note_audio_cache[midi_note] = synthesize_violin_tone(midi_to_freq(midi_note), note_duration)

    if not primary_midis:
        empty = np.array([])
        return empty, [], [], empty, empty, note_duration, cycle_shifts

    note_length_samples = len(next(iter(note_audio_cache.values())))
    total_duration = max(max(primary_onsets), max(secondary_onsets)) + note_duration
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

    return (
        normalize(voice_one + voice_two_mix * voice_two),
        primary_midis,
        secondary_midis,
        np.array(primary_onsets),
        np.array(secondary_onsets),
        note_duration,
        cycle_shifts,
    )


def draw_staff(
    primary_midis: list[int],
    secondary_midis: list[int],
    primary_onsets: np.ndarray,
    secondary_onsets: np.ndarray,
    note_duration: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_facecolor("#fbf7ef")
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
    ax.scatter(primary_x, primary_array, s=180, color="#24405f", zorder=3)
    ax.vlines(primary_x + 0.12, primary_array, primary_array + 5, color="#24405f", linewidth=1.5)
    ax.scatter(secondary_x, secondary_array, s=90, facecolors="none", edgecolors="#a64b2a", zorder=3)
    ax.vlines(secondary_x - 0.1, secondary_array - 5, secondary_array, color="#a64b2a", linewidth=1.0)

    ax.set_xlim(-0.75, xmax)
    ax.set_ylim(57, 84)
    ax.set_xticks(np.arange(0, int(np.ceil(xmax))))
    ax.set_xticklabels([str(index + 1) for index in range(int(np.ceil(xmax)))])
    ax.set_yticks([])
    ax.set_title("Score view: identical material, gradually offset entrances")
    ax.set_xlabel("Note positions")
    fig.tight_layout()
    return fig


def draw_playhead_map(
    primary_midis: list[int],
    secondary_midis: list[int],
    primary_onsets: np.ndarray,
    secondary_onsets: np.ndarray,
    note_duration: float,
    cycle_length: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 4))
    voice_specs = [
        ("Voice 1", 18, "#24405f", primary_midis, primary_onsets),
        ("Voice 2", 8, "#a64b2a", secondary_midis, secondary_onsets),
    ]

    max_time = max(float(np.max(primary_onsets)), float(np.max(secondary_onsets))) + note_duration
    for label, y, color, midis, onsets in voice_specs:
        bars = [(float(onset), note_duration) for onset in onsets]
        ax.broken_barh(bars, (y, 6), facecolors=color, alpha=0.78)
        for onset, midi_note in zip(onsets, midis):
            ax.text(float(onset) + note_duration / 2, y + 3, midi_to_note_name(midi_note), ha="center", va="center", color="white", fontsize=7)
        ax.text(-0.45, y + 3, label, ha="right", va="center", fontsize=10)

    if cycle_length > 0:
        for boundary in np.arange(cycle_length, max_time + cycle_length, cycle_length):
            ax.axvline(boundary, color="#777777", linestyle="--", linewidth=0.9, alpha=0.65)

    ax.set_xlim(0, max_time)
    ax.set_ylim(4, 28)
    ax.set_yticks([])
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Playhead timeline: note blocks reveal the growing phase offset")
    fig.tight_layout()
    return fig


def draw_phase_gap(cycle_shifts: list[float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cycle_numbers = np.arange(1, len(cycle_shifts) + 1)
    ax.plot(cycle_numbers, np.array(cycle_shifts) * 1000, marker="o", color="#a64b2a", linewidth=2.2)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Voice 2 delay (ms)")
    ax.set_title("Phase drift by cycle")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    apply_style()

    if "phase_preset_name" not in st.session_state:
        st.session_state.phase_preset_name = "Driving lattice"
    if "phase_motif_text" not in st.session_state:
        st.session_state.phase_motif_text = " ".join(PRESET_MOTIFS[st.session_state.phase_preset_name])

    st.title("Violin Phase")
    st.markdown(
        """
        Two violin lines play the same motif. Nothing about the notes changes. Only the timing drifts,
        and that small offset is enough to create new rhythmic shapes.
        """
    )

    intro_a, intro_b, intro_c = st.columns(3)
    with intro_a:
        st.metric("Motif", "Short repeated note pattern")
    with intro_b:
        st.metric("Cycle", "One complete pass through the motif")
    with intro_c:
        st.metric("Phase drift", "Extra delay added to voice 2 each cycle")

    with st.sidebar:
        st.header("Process controls")
        preset_name = st.selectbox("Motif preset", list(PRESET_MOTIFS.keys()), key="phase_preset_name")
        if st.button("Load motif preset", use_container_width=True):
            st.session_state.phase_motif_text = " ".join(PRESET_MOTIFS[preset_name])
        with st.form("phase_form"):
            motif_text = st.text_input("Motif notes", value=st.session_state.phase_motif_text)
            bpm = st.slider("Tempo (BPM)", min_value=84, max_value=220, value=188)
            repeats = st.slider("Cycle repeats", min_value=2, max_value=8, value=5)
            note_length_beats = st.select_slider("Beats per note", options=[0.5, 1.0, 1.5, 2.0], value=1.0)
            phase_step_ms = st.slider("Added delay per cycle (ms)", min_value=0, max_value=180, value=32)
            voice_two_mix = st.slider("Voice 2 mix", min_value=0.0, max_value=1.0, value=0.85, step=0.05)
            submitted = st.form_submit_button("Apply process settings", use_container_width=True)
            if submitted:
                st.session_state.phase_motif_text = motif_text

        st.caption("The sound source stays a violin-like synthetic model so the app can focus on timing rather than tone design.")

    selected_melody = parse_motif(st.session_state.phase_motif_text)
    if len(selected_melody) < 2:
        st.warning("Enter at least two valid notes such as `E5 F#5 B4 C#5`.")
        st.stop()

    st.info(
        "Listen for three layers at once: the motif itself, the cycle structure, and the phase drift. The motif repeats exactly. Each cycle replays it. The drift is the extra lateness added to the second voice at every new cycle."
    )

    loop_audio, primary_midis, secondary_midis, primary_onsets, secondary_onsets, note_duration, cycle_shifts = build_phase_loop(
        selected_melody,
        bpm,
        note_length_beats,
        phase_step_ms,
        repeats,
        voice_two_mix,
    )

    cycle_length = len(selected_melody) * note_duration
    st.audio(write_audio(loop_audio), format="audio/wav")
    st.caption("The interesting moments happen when the same notes stop landing together and begin implying fresh accents.")

    score_col, timeline_col = st.columns(2)
    with score_col:
        st.pyplot(draw_staff(primary_midis, secondary_midis, primary_onsets, secondary_onsets, note_duration))
    with timeline_col:
        st.pyplot(draw_playhead_map(primary_midis, secondary_midis, primary_onsets, secondary_onsets, note_duration, cycle_length))

    summary_a, summary_b, summary_c = st.columns([1, 1, 1.1])
    with summary_a:
        st.dataframe(
            [{"Step": step + 1, "Motif note": note} for step, note in enumerate(selected_melody)],
            use_container_width=True,
        )
    with summary_b:
        st.dataframe(
            [{"Cycle": cycle_index + 1, "Voice 2 delay": f"{round(shift * 1000)} ms"} for cycle_index, shift in enumerate(cycle_shifts)],
            use_container_width=True,
        )
    with summary_c:
        st.pyplot(draw_phase_gap(cycle_shifts))

    st.info(
        f"Each cycle lasts `{cycle_length:.2f}` seconds. Dashed lines in the playhead timeline mark cycle boundaries, so you can watch the offset grow even though the motif itself never changes."
    )


if __name__ == "__main__":
    main()
