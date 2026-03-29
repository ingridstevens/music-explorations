# What Makes a Violin Sound Like a Violin?

This project is a focused Streamlit app about violin timbre.

It centers on one question:

Why does a violin playing A4 sound different from a pure sine wave, a trumpet, or a synth playing the same pitch?

The answer is harmonic content. A played violin note contains a fundamental frequency plus a distinctive stack of overtones. This app lets you shape that overtone profile and then reuse it inside a looping violin phase piece.

## What the app does

- Compare a pure tone against a violin-like synthesized tone at the same pitch
- Adjust the relative strength of the first several harmonics
- View the waveform and spectrum created by that harmonic fingerprint
- Build a looping phase piece using the same violin timbre
- See a score-style note view and a pitch timeline for the loop

## Project structure

- `app.py`: main Streamlit app
- `requirements.txt`: minimal Python dependencies
- `composition.ly`, `composition.pdf`, `composition.midi`: earlier notation artifacts kept as references
- `harmonics.py`: older experiment, not the main app

## Run locally

1. Create and activate a virtual environment if you do not already have one.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

4. Open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## Suggested framing for the accompanying article

The app is designed to support a story like this:

- Start with one note, such as A4 at 440 Hz
- Show that pitch alone does not determine instrument identity
- Introduce harmonics as integer multiples of the fundamental
- Compare a smooth pure tone with a richer bowed-string waveform
- Reuse that harmonic fingerprint inside a short looping composition

That makes the project both an explainer and a playable demo.
