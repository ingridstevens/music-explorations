# Music Explorations

This repository is a collection of small computational music experiments built in Streamlit.

Right now it contains two focused violin projects:

- `violin-timbre-lab/`: an interactive explainer about why a violin note sounds different from a pure tone, with harmonic controls, spectrum views, and a Fourier build visualization.
- `violin-phase/`: a Reich-inspired phase piece playground where two synthetic violin lines repeat the same motif and gradually drift apart in time.

## Repository layout

- `violin-timbre-lab/`: standalone app, sample asset, and project README
- `violin-phase/`: standalone app, generated notation references, and project README
- `archive/`: older experiments and legacy artifacts kept out of the main apps

## How to run the projects

Each project keeps its own `requirements.txt` so it can be installed and run independently.

### Violin Timbre Lab

```bash
cd violin-timbre-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Violin Phase

```bash
cd violin-phase
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes on project boundaries

- Dependencies stay per project for now. The dependency set is still small, but separate files make each app easier to lift out, publish, or evolve independently.
- `archive/upload_harmonic_analyzer.py` is preserved as an older upload-analysis experiment rather than folded into the main apps. That keeps the teaching flow cleaner while still saving the exploratory work.
- Generated notation outputs are kept intentionally under `violin-phase/assets/generated/` as reference material, not as runtime requirements.

## Medium article mapping

- `violin-timbre-lab` maps naturally to an article about harmonics, overtones, spectrum, and Fourier synthesis.
- `violin-phase` maps naturally to a companion article about motifs, cycles, phase drift, and Reich-style process music.

Screenshots or GIFs can be added later if you want the GitHub landing page to feel more polished.
