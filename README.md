# PDF Straightener & OCR Studio (Streamlit)

A lightweight Streamlit web app built for fixing **duplex-scanned PDFs** where alternate pages are upside-down (180° inverted), crooked/tilted, or scanned as off-center **2-up folded booklets** (such as university exam question papers), then running **Tesseract OCR** to export a clean **A4 searchable PDF** and plain text.

## Features

- **Auto-orientation & fine deskew**: Detects 0° / 90° / 180° / 270° rotation per page via Tesseract OSD + readability scoring (plus deterministic duplex modes), and automatically straightens small scanner tilt angles (±6°).
- **Adaptive 2-up booklet splitting & smart reordering**: Automatically locates the true vertical crease/gutter (35%–65% of page width) with a small safety overlap so off-center scans never slice through text, drops blank back covers, and orders 4-page booklets into reading order (`Page 1 → Page 2 → Page 3 → Page 4`).
- **Uniform A4 readable-area framing**: Centers all readable content inside standard A4 margins (595 × 842 pt at the chosen DPI) so nothing runs off the edge when viewing or printing.
- **Visual review & manual overrides**: Preview every page in a grid, rotate individual pages by 90° or 180°, swap page order, or exclude pages before exporting.
- **Searchable PDF + Text export**: Embeds a selectable OCR text layer into the A4 PDF and provides a downloadable `.txt` transcript.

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
