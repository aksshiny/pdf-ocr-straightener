"""Streamlit app for straightening duplex-scanned PDFs, deskewing, reordering booklets, and running OCR."""

from __future__ import annotations

import os
from typing import List

import streamlit as st

from pdf_processor import (
    ProcessedPage,
    build_searchable_pdf_and_text,
    deskew_image,
    frame_to_standard_page,
    process_pdf,
    rotate_cw,
)

st.set_page_config(
    page_title="PDF Straightener & OCR Studio",
    page_icon="📄",
    layout="wide",
)

st.title("📄 PDF Straightener & OCR Studio")
st.caption(
    "Fix upside-down & tilted duplex scans, split off-center 2-up booklets cleanly into A4 margins, "
    "and export a searchable OCR PDF + plain text."
)

# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Processing Settings")

    rotation_label = st.selectbox(
        "Page Orientation Detection",
        options=[
            "Auto-detect Orientation (OCR — Recommended)",
            "Flip Every Even Page 180° (Duplex Scan)",
            "Flip Every Odd Page 180°",
            "No Auto-Rotation (Manual Only)",
        ],
        index=0,
        help="Auto-detect checks each page individually so mixed upright/inverted scans are all straightened.",
    )
    rotation_map = {
        "Auto-detect Orientation (OCR — Recommended)": "auto",
        "Flip Every Even Page 180° (Duplex Scan)": "even_180",
        "Flip Every Odd Page 180°": "odd_180",
        "No Auto-Rotation (Manual Only)": "none",
    }
    rotation_mode = rotation_map[rotation_label]

    auto_deskew = st.checkbox(
        "Auto-deskew crooked/tilted scans (±6°)",
        value=True,
        help="Straightens small scanner tilt angles so lines of text sit horizontally.",
    )

    fit_to_a4 = st.checkbox(
        "Fit content inside uniform A4 margins",
        value=True,
        help="Centers all readable text onto a standard A4 page with clean white margins so nothing is cut off.",
    )

    st.divider()
    booklet_mode = st.checkbox(
        "Split 2-up booklet spreads into single pages",
        value=True,
        help="Enable for folded landscape sheets (e.g., 4-page exam papers scanned 2 pages per side).",
    )

    booklet_order = "auto"
    adaptive_gutter = True
    if booklet_mode:
        adaptive_gutter = st.checkbox(
            "Smart adaptive fold/gutter detection",
            value=True,
            help="Automatically finds the true center crease (35%–65%) so off-center scans never slice through text.",
        )
        order_label = st.selectbox(
            "Booklet Page Order",
            options=[
                "Auto-detect Outer/Inner Spreads (Recommended)",
                "Outer Spread First ([4 | 1] then [2 | 3])",
                "Inner Spread First ([2 | 3] then [4 | 1])",
                "Simple Left → Right Split",
            ],
            index=0,
            help="Auto-detect works even when some booklets were scanned cover-first and others inner-spread-first.",
        )
        order_map = {
            "Auto-detect Outer/Inner Spreads (Recommended)": "auto",
            "Outer Spread First ([4 | 1] then [2 | 3])": "outer_first",
            "Inner Spread First ([2 | 3] then [4 | 1])": "inner_first",
            "Simple Left → Right Split": "left_right",
        }
        booklet_order = order_map[order_label]

    drop_blank = st.checkbox(
        "Automatically drop blank pages",
        value=True,
        help="Removes blank back-cover halves and empty scanner pages.",
    )

    st.divider()
    dpi = st.slider("Render Quality (DPI)", min_value=150, max_value=300, value=200, step=25)
    ocr_lang = st.text_input(
        "Tesseract OCR Language",
        value="eng",
        help="Use 'eng' for English, or combine languages like 'eng+hin' if installed in packages.txt.",
    )

# ── Session State ─────────────────────────────────────────────────────────────
if "pages" not in st.session_state:
    st.session_state.pages: List[ProcessedPage] = []
if "source_name" not in st.session_state:
    st.session_state.source_name = ""
if "last_dpi" not in st.session_state:
    st.session_state.last_dpi = 200
if "ocr_pdf_bytes" not in st.session_state:
    st.session_state.ocr_pdf_bytes = None
if "ocr_text" not in st.session_state:
    st.session_state.ocr_text = ""

# ── Step 1: Upload & Process ──────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a scanned PDF", type=["pdf"])

if uploaded_file is not None:
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_analyze = st.button("1. Straighten & Organize Pages", type="primary", use_container_width=True)
    with col_info:
        st.info(
            f"Loaded **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB). "
            "Adjust settings in the sidebar if needed, then click **Straighten & Organize Pages**."
        )

    if run_analyze:
        st.session_state.ocr_pdf_bytes = None
        st.session_state.ocr_text = ""
        progress_bar = st.progress(0.0, text="Starting...")

        def on_progress(msg: str, frac: float) -> None:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg)

        pages = process_pdf(
            pdf_bytes=uploaded_file.getvalue(),
            rotation_mode=rotation_mode,
            booklet_mode=booklet_mode,
            booklet_order=booklet_order,
            adaptive_gutter=adaptive_gutter,
            auto_deskew=auto_deskew,
            fit_to_a4=fit_to_a4,
            drop_blank_pages=drop_blank,
            dpi=dpi,
            ocr_lang=ocr_lang.strip() or "eng",
            progress_cb=on_progress,
        )
        progress_bar.empty()
        st.session_state.pages = pages
        st.session_state.last_dpi = dpi
        st.session_state.source_name = os.path.splitext(uploaded_file.name)[0]
        st.success(f"Organized **{len(pages)}** pages. Review below, tweak if needed, then run OCR.")

# ── Step 2: Visual Preview & Manual Tweaks ────────────────────────────────────
pages: List[ProcessedPage] = st.session_state.pages

if pages:
    st.divider()
    header_col, action_col = st.columns([2, 1])
    with header_col:
        included_count = sum(1 for p in pages if p.include)
        st.subheader(f"2. Review & Fine-Tune Pages ({included_count}/{len(pages)} included)")
    with action_col:
        run_ocr = st.button(
            "3. Run OCR & Build Searchable PDF",
            type="primary",
            use_container_width=True,
            disabled=(included_count == 0),
        )

    cols_per_row = 3
    for row_start in range(0, len(pages), cols_per_row):
        cols = st.columns(cols_per_row)
        for offset in range(cols_per_row):
            idx = row_start + offset
            if idx >= len(pages):
                break
            page = pages[idx]
            with cols[offset]:
                with st.container(border=True):
                    meta_bits = []
                    if page.applied_rotation:
                        meta_bits.append(f"rot {page.applied_rotation}°")
                    if page.deskew_angle:
                        meta_bits.append(f"deskew {page.deskew_angle:+.1f}°")
                    if page.gutter_pct is not None:
                        meta_bits.append(f"split {page.gutter_pct:.0f}%")
                    meta_str = f"  \n_{', '.join(meta_bits)}_" if meta_bits else ""
                    st.markdown(f"**Page {idx + 1}** — {page.label}{meta_str}")
                    st.image(page.image, use_container_width=True)

                    c1, c2, c3, c4 = st.columns(4)
                    if c1.button("↻ 90°", key=f"rot90_{page.page_id}", help="Rotate 90° clockwise"):
                        rotated = rotate_cw(page.image, 90)
                        if fit_to_a4:
                            rotated = frame_to_standard_page(rotated, dpi=st.session_state.last_dpi, portrait_a4=booklet_mode)
                        page.image = rotated
                        page.applied_rotation = (page.applied_rotation + 90) % 360
                        st.session_state.ocr_pdf_bytes = None
                        st.rerun()

                    if c2.button("⇅ 180°", key=f"rot180_{page.page_id}", help="Flip 180°"):
                        page.image = rotate_cw(page.image, 180)
                        page.applied_rotation = (page.applied_rotation + 180) % 360
                        st.session_state.ocr_pdf_bytes = None
                        st.rerun()

                    if c3.button("⬅", key=f"left_{page.page_id}", disabled=(idx == 0), help="Move earlier"):
                        pages[idx - 1], pages[idx] = pages[idx], pages[idx - 1]
                        st.session_state.ocr_pdf_bytes = None
                        st.rerun()

                    if c4.button("➡", key=f"right_{page.page_id}", disabled=(idx == len(pages) - 1), help="Move later"):
                        pages[idx + 1], pages[idx] = pages[idx], pages[idx + 1]
                        st.session_state.ocr_pdf_bytes = None
                        st.rerun()

                    page.include = st.checkbox(
                        "Include in export",
                        value=page.include,
                        key=f"inc_{page.page_id}",
                    )

    # ── Step 3: Run OCR & Downloads ───────────────────────────────────────────
    if run_ocr:
        ocr_bar = st.progress(0.0, text="Running OCR...")

        def on_ocr_progress(done: int, total: int) -> None:
            ocr_bar.progress(done / max(total, 1), text=f"OCR complete on page {done}/{total}...")

        pdf_out, text_out = build_searchable_pdf_and_text(
            pages=pages,
            ocr_lang=ocr_lang.strip() or "eng",
            dpi=st.session_state.last_dpi,
            progress_cb=on_ocr_progress,
        )
        ocr_bar.empty()
        st.session_state.ocr_pdf_bytes = pdf_out
        st.session_state.ocr_text = text_out
        st.success("OCR finished! Download your searchable A4 PDF and extracted text below.")

    if st.session_state.ocr_pdf_bytes:
        st.divider()
        st.subheader("Download Results")
        base = st.session_state.source_name or "document"
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="📥 Download Searchable Straightened PDF (A4)",
                data=st.session_state.ocr_pdf_bytes,
                file_name=f"{base}_straightened_ocr.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="📝 Download Extracted OCR Text (.txt)",
                data=st.session_state.ocr_text.encode("utf-8"),
                file_name=f"{base}_ocr.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with st.expander("Preview Extracted OCR Text", expanded=False):
            st.text_area(
                "OCR Output",
                value=st.session_state.ocr_text,
                height=350,
                label_visibility="collapsed",
            )
