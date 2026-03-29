# Violin Phase

`violin-phase` is a Streamlit app for exploring a simple Reich-style process with a synthetic violin sound.

The idea is deliberately narrow:

- A motif is a short repeating note pattern.
- A cycle is one complete pass through that motif.
- Phase drift happens when the second voice starts each cycle slightly later than the first.

## What it includes

- A violin-like synthesized default sound source
- Musically cleaner preset motifs
- Controls for tempo, cycle count, note length, phase drift, and blend
- A score-style overview plus a clearer playhead timeline
- Drift tracking so you can see how far the second voice has moved

## Project assets

- `assets/generated/composition.ly`
- `assets/generated/composition.midi`
- `assets/generated/composition.pdf`

These are kept as reference outputs from earlier exploration, not as required inputs for the app.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Suggested article angle

This project pairs well with a Medium article about process music, phasing, and how tiny timing offsets create new rhythmic patterns without changing the notes themselves.
