# SketchSense
Live Demo : https://sketchsense-web.vercel.app/

**Real-Time Client-Side Doodle Recognition with TensorFlow.js**

SketchSense is a 100% client-side AI web application that recognizes hand-drawn doodles directly in the browser — with zero backend, zero database, and zero network latency after initial page load. Ready for instant static deployment on **Vercel** or **GitHub Pages**.

## Key Features

- **100% Client-Side Inference**: Runs a custom TensorFlow.js (`v4.22.0`) `LayersModel` (~730 KB total) entirely in the user's browser via WebGL/CPU.
- **15-Class Lightweight CNN (~94% Accuracy)**: 3-layer convolutional neural network trained on 150,000 samples (10,000 per class) from Google's Quick, Draw! bitmap dataset with training-only rotation, zoom, and translation augmentation.
- **Free Draw & 30-Second Game Mode**:
  - **Free Draw**: Sketch freely and watch live Top-5 predictions update with animated confidence bars after each stroke.
  - **Game Mode**: Beat a 30-second countdown to draw random prompts; wins trigger automatically when the target hits #1 above 60% confidence, with `localStorage` high-score persistence.
- **Live 28×28 Preprocessing Preview**: Crops the tight bounding box of the sketch, pads it into a centered square, downscales to `28×28`, inverts to white-on-black, boosts stroke contrast (`1.8×`), and displays the exact tensor fed to the CNN.
- **Smooth Sketchpad & Pen Size Control**: Supports mouse and touch drawing with an adjustable **Pen Size** slider (`8px–32px`, default `20px`) with a live preview dot, non-destructive stroke widths, **Undo** (`Ctrl/Cmd+Z`), and **Clear** (`Esc`).

## Recognized Classes (15)

`apple` · `bicycle` · `car` · `cat` · `clock` · `cloud` · `crown` · `fish` · `flower` · `guitar` · `house` · `key` · `star` · `sun` · `umbrella`

## Tech Stack

- **Frontend**: Vanilla HTML5, CSS3, ES6 JavaScript, HTML5 Canvas (Pointer Events)
- **In-Browser ML**: TensorFlow.js `v4.22.0` (loaded via jsDelivr CDN)
- **Training Pipeline**: Python, TensorFlow / Keras, NumPy, Google Quick, Draw! GCS `.npy` dataset

## Project Structure

```text
sketchsense/
├── training/
│   ├── train_model.py      # Downloads Quick, Draw! .npy data, trains augmented 3-layer CNN, exports TF.js model
│   └── requirements.txt    # Python training dependencies (tensorflow, numpy)
└── web/                    # Self-contained static site root
    ├── index.html          # SketchSense UI shell
    ├── styles.css          # Responsive sketchbook layout & animated confidence bars
    ├── app.js              # Canvas, pen controls, 28×28 preprocessing, TF.js inference & Game Mode
    ├── classes.json        # Ordered list of the 15 classes
    └── model/              # Exported TF.js LayersModel (~730 KB)
        ├── model.json
        └── group1-shard1of1.bin
```

## Run Locally

Serve the `web/` directory with any static HTTP server (browsers require HTTP for `fetch` of `./model/model.json`):

```bash
python -m http.server 8080 --directory web
```

Then open [http://localhost:8080](http://localhost:8080) in your browser.

## Retrain the Model (Optional)

The pre-trained model is already included in `web/model/`. To retrain from scratch (locally or on Google Colab):

```bash
pip install -r training/requirements.txt
python training/train_model.py
```

`train_model.py` uses HTTP Range requests to download 10,000 samples per class (~117 MB total instead of ~1.6 GB), applies light training-only data augmentation via `tf.data.Dataset`, trains for up to 12 epochs with `ReduceLROnPlateau` and `EarlyStopping(restore_best_weights=True)`, and exports directly to `web/model/` and `web/classes.json`.

## Static Deployment

All frontend asset paths (`./styles.css`, `./app.js`, `./classes.json`, `./model/model.json`) are relative:

- **Vercel**: Import the GitHub repository, set **Root Directory** to `web`, and keep **Framework Preset** as `Other` (no build command required).
- **GitHub Pages**: Deploy the `web/` directory directly from your branch or via GitHub Actions.
