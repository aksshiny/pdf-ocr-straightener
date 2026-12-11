# PDF Straightener & OCR Studio (Streamlit)

A lightweight Streamlit web app built for fixing **duplex-scanned PDFs** where alternate pages are upside-down (180° inverted) and/or scanned as **2-up folded booklets** (such as university exam question papers), then running **Tesseract OCR** to export a searchable PDF and plain text.

## Features

- **Straightens inverted pages**: Supports deterministic duplex rules (*Flip Every Even Page 180°* or *Flip Every Odd Page 180°*) as well as automatic orientation detection via Tesseract OSD + readability scoring.
- **2-up booklet splitting & smart reordering**: Splits landscape spreads vertically into individual portrait pages, drops blank back-cover pages, and automatically orders 4-page booklets into reading order (`Page 1 → Page 2 → Page 3 → Page 4`)—even when different booklets inside the same PDF were scanned outer-spread-first (`[4 | 1], [2 | 3]`) vs. inner-spread-first (`[2 | 3], [4 | 1]`).
- **Visual review & manual overrides**: Preview every page in a grid, rotate individual pages by 90° or 180°, swap page order, or exclude pages before exporting.
- **Searchable PDF + Text export**: Embeds an invisible selectable OCR text layer into the straightened PDF and provides a downloadable `.txt` transcript.

## Deploy to Streamlit Community Cloud (via GitHub)

1. Create a new repository on [GitHub](https://github.com/new) (e.g., `pdf-ocr-straightener`).
2. Upload or push all files in this folder (`app.py`, `pdf_processor.py`, `requirements.txt`, `packages.txt`, `README.md`, `.gitignore`) to the root of your repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: PDF Straightener & OCR Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/pdf-ocr-straightener.git
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and click **New app**.
4. Select your repository, branch `main`, and main file path `app.py`, then click **Deploy**.
   - `packages.txt` automatically installs `tesseract-ocr` on Streamlit Community Cloud.
   - `requirements.txt` installs all Python dependencies.

## Run Locally

### 1. Install Tesseract OCR
- **Windows**: Download the installer from [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add it to your `PATH`.
- **macOS**: `brew install tesseract`
- **Ubuntu / Debian**: `sudo apt-get install tesseract-ocr tesseract-ocr-eng`

### 2. Install Python dependencies & launch
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
.
├── app.py               # Streamlit UI (upload, preview, manual controls, downloads)
├── pdf_processor.py     # Rendering, straightening, booklet splitting/reordering & OCR
├── requirements.txt     # Python dependencies
├── packages.txt         # System apt packages for Streamlit Community Cloud
├── .gitignore
└── README.md
```
