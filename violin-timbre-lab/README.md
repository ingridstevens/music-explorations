# Violin Timbre Lab

`violin-timbre-lab` is a Streamlit app about one musical question:

Why does a violin playing a note feel so different from a pure sine wave playing the same pitch?

The app answers that question as a guided story:

1. Hear the difference
2. Inspect the harmonic fingerprint
3. See the Fourier build

## What it includes

- A sample-derived violin preset based on `assets/violin-example.wav`
- A side-by-side comparison between a pure tone and a violin-like synthetic tone
- A harmonic bar chart and frequency spectrum
- A Fourier build view showing how layered sine waves become a richer waveform
- Short glossary-style explanations for harmonic, overtone, spectrum, and Fourier build

## What it intentionally does not include

- No phase-piece interface
- No Reich/process-music language
- No upload workflow in the main UI

An older upload-based analysis experiment is preserved at [`../archive/upload_harmonic_analyzer.py`](/Users/ingrid/Developer/music-explorations/archive/upload_harmonic_analyzer.py), but it stays out of the primary app so the teaching flow remains focused.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Suggested article angle

This project pairs well with a Medium article about how instrument identity emerges from harmonic structure rather than pitch alone.
