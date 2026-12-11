"""Core PDF straightening, 2-up booklet splitting/reordering, and OCR engine."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image
from pypdf import PdfReader, PdfWriter


@dataclass
class ProcessedPage:
    """Represents a single processed page ready for review, reordering, and OCR."""

    page_id: str
    image: Image.Image
    source_sheet: int  # 1-based original PDF page number
    half: str = "full"  # "full", "left", or "right"
    applied_rotation: int = 0  # Clockwise degrees applied to original sheet
    is_blank: bool = False
    label: str = ""
    ocr_text: str = ""
    include: bool = True


def render_pdf_to_images(
    pdf_bytes: bytes,
    dpi: int = 200,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[Image.Image]:
    """Render every page of a PDF byte stream to RGB PIL Images."""
    scale = dpi / 72.0
    doc = pdfium.PdfDocument(pdf_bytes)
    total = len(doc)
    images: List[Image.Image] = []
    try:
        for idx in range(total):
            page = doc[idx]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            images.append(pil_img)
            page.close()
            if progress_cb:
                progress_cb(idx + 1, total)
    finally:
        doc.close()
    return images


def rotate_cw(image: Image.Image, degrees_cw: int) -> Image.Image:
    """Rotate a PIL image clockwise by 0, 90, 180, or 270 degrees."""
    deg = degrees_cw % 360
    if deg == 0:
        return image
    if deg == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if deg == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return image.transpose(Image.Transpose.ROTATE_90)
    return image.rotate(-deg, expand=True, fillcolor="white")


def _quick_ocr_score(image: Image.Image, lang: str = "eng") -> float:
    """Return a fast readability score combining word confidence and alpha characters."""
    # Downscale for speed during orientation scoring
    w, h = image.size
    max_dim = 1200
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        sample = image.resize((int(w * ratio), int(h * ratio)), Image.Resampling.BILINEAR)
    else:
        sample = image

    data = pytesseract.image_to_data(
        sample,
        lang=lang,
        config="--psm 6",
        output_type=pytesseract.Output.DICT,
    )
    score = 0.0
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        cleaned = text.strip()
        try:
            c = float(conf)
        except (ValueError, TypeError):
            continue
        if c > 30 and len(cleaned) >= 2 and sum(ch.isalpha() for ch in cleaned) >= 2:
            score += (c / 100.0) * len(cleaned)
    return score


def detect_rotation_cw(image: Image.Image, lang: str = "eng") -> int:
    """Detect clockwise rotation (0, 90, 180, 270) needed to make a page upright.

    Uses Tesseract OSD first; falls back to 0° vs 180° OCR readability scoring
    when noisy scans cause low OSD confidence.
    """
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        rot = int(osd.get("rotate", 0)) % 360
        conf = float(osd.get("orientation_conf", 0.0))
        if conf >= 2.0 and rot in (0, 90, 180, 270):
            return rot
    except Exception:
        pass

    # Fallback: compare upright (0°) vs upside-down (180°) readability
    score_0 = _quick_ocr_score(image, lang=lang)
    score_180 = _quick_ocr_score(rotate_cw(image, 180), lang=lang)
    return 180 if score_180 > score_0 * 1.15 else 0


def is_blank_page(image: Image.Image, ink_threshold: float = 0.0025) -> bool:
    """Detect whether a scanned page is effectively blank.

    Crops out a 7% border margin to ignore scanner edge shadows and dust specks,
    then checks the fraction of dark pixels.
    """
    gray = image.convert("L")
    arr = np.asarray(gray)
    h, w = arr.shape
    my, mx = int(h * 0.07), int(w * 0.07)
    inner = arr[my : h - my, mx : w - mx]
    if inner.size == 0:
        return True
    # Use a dark pixel cutoff of 160 to ignore light paper speckles
    dark_ratio = float(np.mean(inner < 160))
    return dark_ratio < ink_threshold


def split_spread(image: Image.Image) -> Tuple[Image.Image, Image.Image]:
    """Split a landscape 2-up spread vertically into (left_page, right_page)."""
    w, h = image.size
    mid = w // 2
    left = image.crop((0, 0, mid, h))
    right = image.crop((mid, 0, w, h))
    return left, right


def _quick_snippet(image: Image.Image, lang: str = "eng") -> str:
    """Extract a quick OCR text snippet for page-order classification."""
    w, h = image.size
    max_dim = 1100
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        sample = image.resize((int(w * ratio), int(h * ratio)), Image.Resampling.BILINEAR)
    else:
        sample = image
    try:
        return pytesseract.image_to_string(sample, lang=lang, config="--psm 6")
    except Exception:
        return ""


def _outer_spread_score(left_img: Image.Image, right_img: Image.Image, lang: str = "eng") -> float:
    """Score how likely a (left, right) spread is the outer booklet spread [p.4 | p.1].

    Higher positive score => outer spread [4 | 1].
    Lower / negative score => inner spread [2 | 3].
    """
    score = 0.0
    left_blank = is_blank_page(left_img)
    right_blank = is_blank_page(right_img)

    # Blank back cover on the left half is a strong signal for [blank(p.4) | cover(p.1)]
    if left_blank and not right_blank:
        score += 6.0

    right_text = "" if right_blank else _quick_snippet(right_img, lang=lang)
    left_text = "" if left_blank else _quick_snippet(left_img, lang=lang)

    # Cover / Page 1 cues on the right half
    cover_patterns = [
        r"\bEXAMINATION",
        r"\bSEMESTER\b",
        r"\bPART\s*[-—–:]?\s*A\b",
        r"\bTIME\s*:",
        r"\bMAX(?:IMUM|\.)\s*MARKS\b",
        r"\bPAPER\b",
        r"\bDEGREE\b",
    ]
    for pat in cover_patterns:
        if re.search(pat, right_text, re.IGNORECASE):
            score += 2.0

    # Inner-spread cues (Part B / Part C / page numbers [2] & [3])
    if re.search(r"\bPART\s*[-—–:]?\s*B\b", left_text, re.IGNORECASE):
        score -= 3.5
    if re.search(r"\bPART\s*[-—–:]?\s*C\b", right_text, re.IGNORECASE):
        score -= 2.5
    if re.search(r"\[\s*4\s*\]", left_text):
        score += 3.0
    if re.search(r"\[\s*2\s*\]", left_text):
        score -= 3.0
    if re.search(r"\[\s*3\s*\]", right_text):
        score -= 3.0

    return score


def process_pdf(
    pdf_bytes: bytes,
    rotation_mode: str = "even_180",
    booklet_mode: bool = True,
    booklet_order: str = "auto",
    drop_blank_pages: bool = True,
    dpi: int = 200,
    ocr_lang: str = "eng",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> List[ProcessedPage]:
    """Render, straighten, optionally split/reorder booklet spreads, and return ProcessedPages.

    Parameters
    ----------
    rotation_mode:
        - "even_180": Rotate every even-numbered PDF page (2, 4, 6, ...) by 180°.
        - "odd_180": Rotate every odd-numbered PDF page (1, 3, 5, ...) by 180°.
        - "auto": Detect orientation per page via Tesseract OSD + readability fallback.
        - "none": Keep original orientation.
    booklet_mode:
        If True, splits landscape 2-up spreads vertically into single pages.
    booklet_order:
        - "auto": Auto-detect outer [4|1] vs inner [2|3] spread per pair of sheets.
        - "outer_first": Sheet 1 is [4|1], Sheet 2 is [2|3] -> outputs [1, 2, 3, 4].
        - "inner_first": Sheet 1 is [2|3], Sheet 2 is [4|1] -> outputs [1, 2, 3, 4].
        - "left_right": Simple Left -> Right order without booklet reordering.
    """
    if progress_cb:
        progress_cb("Rendering PDF pages...", 0.05)

    raw_images = render_pdf_to_images(
        pdf_bytes,
        dpi=dpi,
        progress_cb=lambda i, n: progress_cb(
            f"Rendered page {i}/{n}", 0.05 + 0.35 * (i / max(n, 1))
        )
        if progress_cb
        else None,
    )

    # Step 1: Straighten each physical sheet
    straightened: List[Tuple[int, Image.Image, int]] = []
    total_sheets = len(raw_images)
    for idx, img in enumerate(raw_images):
        sheet_num = idx + 1
        if rotation_mode == "even_180":
            rot = 180 if sheet_num % 2 == 0 else 0
        elif rotation_mode == "odd_180":
            rot = 180 if sheet_num % 2 == 1 else 0
        elif rotation_mode == "auto":
            rot = detect_rotation_cw(img, lang=ocr_lang)
        else:
            rot = 0

        fixed_img = rotate_cw(img, rot)
        straightened.append((sheet_num, fixed_img, rot))
        if progress_cb:
            progress_cb(
                f"Straightened sheet {sheet_num}/{total_sheets} (rotated {rot}°)",
                0.40 + 0.25 * (sheet_num / max(total_sheets, 1)),
            )

    # Step 2: Non-booklet mode -> return straightened full pages
    if not booklet_mode:
        results: List[ProcessedPage] = []
        for sheet_num, img, rot in straightened:
            blank = is_blank_page(img)
            if drop_blank_pages and blank:
                continue
            results.append(
                ProcessedPage(
                    page_id=f"s{sheet_num}_full",
                    image=img,
                    source_sheet=sheet_num,
                    half="full",
                    applied_rotation=rot,
                    is_blank=blank,
                    label=f"Sheet {sheet_num}",
                )
            )
        if progress_cb:
            progress_cb("Done preparing pages.", 1.0)
        return results

    # Step 3: Booklet mode -> split spreads and order into reading sequence
    results = []
    if booklet_order == "left_right":
        for sheet_num, img, rot in straightened:
            if img.width > img.height * 1.1:
                left_img, right_img = split_spread(img)
                for half_name, half_img in (("left", left_img), ("right", right_img)):
                    blank = is_blank_page(half_img)
                    if drop_blank_pages and blank:
                        continue
                    results.append(
                        ProcessedPage(
                            page_id=f"s{sheet_num}_{half_name}",
                            image=half_img,
                            source_sheet=sheet_num,
                            half=half_name,
                            applied_rotation=rot,
                            is_blank=blank,
                            label=f"Sheet {sheet_num} ({half_name.title()})",
                        )
                    )
            else:
                blank = is_blank_page(img)
                if not (drop_blank_pages and blank):
                    results.append(
                        ProcessedPage(
                            page_id=f"s{sheet_num}_full",
                            image=img,
                            source_sheet=sheet_num,
                            half="full",
                            applied_rotation=rot,
                            is_blank=blank,
                            label=f"Sheet {sheet_num}",
                        )
                    )
        if progress_cb:
            progress_cb("Done splitting spreads.", 1.0)
        return results

    # Paired 4-page booklet ordering: process sheets in pairs (2 spreads = 1 booklet)
    pair_count = (total_sheets + 1) // 2
    for pair_idx in range(0, total_sheets, 2):
        booklet_num = (pair_idx // 2) + 1
        s1_num, s1_img, s1_rot = straightened[pair_idx]

        # Handle odd trailing sheet gracefully
        if pair_idx + 1 >= total_sheets:
            if s1_img.width > s1_img.height * 1.1:
                l1, r1 = split_spread(s1_img)
                for half_name, half_img in (("right", r1), ("left", l1)):
                    blank = is_blank_page(half_img)
                    if not (drop_blank_pages and blank):
                        results.append(
                            ProcessedPage(
                                page_id=f"s{s1_num}_{half_name}",
                                image=half_img,
                                source_sheet=s1_num,
                                half=half_name,
                                applied_rotation=s1_rot,
                                is_blank=blank,
                                label=f"Booklet {booklet_num} · Sheet {s1_num} ({half_name.title()})",
                            )
                        )
            else:
                blank = is_blank_page(s1_img)
                if not (drop_blank_pages and blank):
                    results.append(
                        ProcessedPage(
                            page_id=f"s{s1_num}_full",
                            image=s1_img,
                            source_sheet=s1_num,
                            half="full",
                            applied_rotation=s1_rot,
                            is_blank=blank,
                            label=f"Booklet {booklet_num} · Sheet {s1_num}",
                        )
                    )
            continue

        s2_num, s2_img, s2_rot = straightened[pair_idx + 1]
        l1, r1 = split_spread(s1_img)
        l2, r2 = split_spread(s2_img)

        if booklet_order == "outer_first":
            outer_is_s1 = True
        elif booklet_order == "inner_first":
            outer_is_s1 = False
        else:
            score_s1 = _outer_spread_score(l1, r1, lang=ocr_lang)
            score_s2 = _outer_spread_score(l2, r2, lang=ocr_lang)
            outer_is_s1 = score_s1 >= score_s2

        if outer_is_s1:
            # S1 = [p.4 | p.1], S2 = [p.2 | p.3]
            ordered_quad = [
                (s1_num, s1_rot, "right", r1, 1),
                (s2_num, s2_rot, "left", l2, 2),
                (s2_num, s2_rot, "right", r2, 3),
                (s1_num, s1_rot, "left", l1, 4),
            ]
        else:
            # S1 = [p.2 | p.3], S2 = [p.4 | p.1]
            ordered_quad = [
                (s2_num, s2_rot, "right", r2, 1),
                (s1_num, s1_rot, "left", l1, 2),
                (s1_num, s1_rot, "right", r1, 3),
                (s2_num, s2_rot, "left", l2, 4),
            ]

        for sh_num, sh_rot, half_name, half_img, b_page in ordered_quad:
            blank = is_blank_page(half_img)
            if drop_blank_pages and blank:
                continue
            results.append(
                ProcessedPage(
                    page_id=f"b{booklet_num}_p{b_page}_s{sh_num}_{half_name}",
                    image=half_img,
                    source_sheet=sh_num,
                    half=half_name,
                    applied_rotation=sh_rot,
                    is_blank=blank,
                    label=f"Booklet {booklet_num} · p.{b_page} (Sheet {sh_num} {half_name.title()})",
                )
            )

        if progress_cb:
            progress_cb(
                f"Ordered booklet {booklet_num}/{pair_count}",
                0.65 + 0.35 * (booklet_num / max(pair_count, 1)),
            )

    return results


def build_searchable_pdf_and_text(
    pages: List[ProcessedPage],
    ocr_lang: str = "eng",
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[bytes, str]:
    """Run Tesseract OCR on included pages, returning (searchable_pdf_bytes, full_text)."""
    active_pages = [p for p in pages if p.include]
    writer = PdfWriter()
    text_sections: List[str] = []
    total = len(active_pages)

    for idx, page in enumerate(active_pages, start=1):
        # 1. Create single-page searchable PDF with embedded OCR text layer
        pdf_page_bytes = pytesseract.image_to_pdf_or_hocr(
            page.image,
            lang=ocr_lang,
            extension="pdf",
        )
        reader = PdfReader(io.BytesIO(pdf_page_bytes))
        for pdf_page in reader.pages:
            writer.add_page(pdf_page)

        # 2. Extract plain text for .txt download & in-app preview
        extracted = pytesseract.image_to_string(page.image, lang=ocr_lang).strip()
        page.ocr_text = extracted
        header = f"===== Page {idx} | {page.label} ====="
        text_sections.append(f"{header}\n{extracted}")

        if progress_cb:
            progress_cb(idx, total)

    output_buf = io.BytesIO()
    writer.write(output_buf)
    return output_buf.getvalue(), "\n\n".join(text_sections)
