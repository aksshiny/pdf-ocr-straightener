"""Core PDF straightening, fine deskew, adaptive 2-up booklet splitting, A4 framing, and OCR engine."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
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
    applied_rotation: int = 0  # Clockwise 90° multiple applied to original sheet
    deskew_angle: float = 0.0  # Fine tilt correction in degrees
    gutter_pct: Optional[float] = None  # Detected split position (%) for 2-up spreads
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
    w, h = image.size
    max_dim = 1200
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        sample = image.resize((int(w * ratio), int(h * ratio)), Image.Resampling.BILINEAR)
    else:
        sample = image

    try:
        data = pytesseract.image_to_data(
            sample,
            lang=lang,
            config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )
    except Exception:
        return 0.0

    score = 0.0
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        cleaned = text.strip()
        try:
            c = float(conf)
        except (ValueError, TypeError):
            continue
        if c > 35 and len(cleaned) >= 2 and sum(ch.isalpha() for ch in cleaned) >= 2:
            score += (c / 100.0) * len(cleaned)
    return score


def detect_rotation_cw(image: Image.Image, lang: str = "eng") -> int:
    """Detect clockwise rotation (0, 90, 180, 270) needed to make a page upright.

    Uses Tesseract OSD first; falls back to comparing OCR readability across
    orientations whenever OSD fails or has low confidence on noisy scans.
    """
    osd_rot: Optional[int] = None
    osd_conf = 0.0
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        osd_rot = int(osd.get("rotate", 0)) % 360
        osd_conf = float(osd.get("orientation_conf", 0.0))
        if osd_conf >= 3.0 and osd_rot in (0, 90, 180, 270):
            return osd_rot
    except Exception:
        pass

    # Compare upright (0°) vs upside-down (180°) readability
    scores = {
        0: _quick_ocr_score(image, lang=lang),
        180: _quick_ocr_score(rotate_cw(image, 180), lang=lang),
    }
    # If both 0° and 180° score poorly (or OSD hinted 90/270), also check 90° and 270°
    if max(scores.values()) < 25.0 or osd_rot in (90, 270):
        scores[90] = _quick_ocr_score(rotate_cw(image, 90), lang=lang)
        scores[270] = _quick_ocr_score(rotate_cw(image, 270), lang=lang)

    best_rot = max(scores, key=lambda r: scores[r])
    if best_rot != 0 and scores[best_rot] > scores[0] * 1.15:
        return best_rot
    return 0


def deskew_image(
    image: Image.Image,
    max_angle: float = 6.0,
    step: float = 0.5,
) -> Tuple[Image.Image, float]:
    """Correct small scanner tilt (±max_angle degrees) using horizontal projection variance.

    Text lines aligned horizontally produce the sharpest alternating dark/white rows,
    maximizing the variance of row sums. Rotates with expand=True and white background
    so zero text is ever clipped.
    """
    gray = image.convert("L")
    w, h = gray.size
    # Downscale to ~700px max dimension for fast angle search
    max_dim = 700
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        small = gray.resize((int(w * ratio), int(h * ratio)), Image.Resampling.BILINEAR)
    else:
        small = gray

    # Crop outer 6% margin during angle search to ignore scanner edge bars
    sw, sh = small.size
    inner = small.crop((int(sw * 0.06), int(sh * 0.06), int(sw * 0.94), int(sh * 0.94)))
    arr_inner = np.asarray(inner)
    # Skip deskew on nearly blank pages
    if float(np.mean(arr_inner < 165)) < 0.004:
        return image, 0.0

    def _proj_variance(angle: float) -> float:
        rot = inner.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        bw = (np.asarray(rot) < 165).astype(np.float32)
        row_sums = bw.sum(axis=1)
        return float(np.var(row_sums))

    # Coarse search
    coarse_angles = np.arange(-max_angle, max_angle + 1e-6, step)
    best_angle = 0.0
    best_var = _proj_variance(0.0)
    for ang in coarse_angles:
        if abs(ang) < 1e-6:
            continue
        v = _proj_variance(float(ang))
        if v > best_var:
            best_var = v
            best_angle = float(ang)

    # Fine refinement (±step around best_angle in 0.2° increments)
    if abs(best_angle) >= 0.3:
        for delta in (-0.4, -0.2, 0.2, 0.4):
            cand = best_angle + delta
            if -max_angle <= cand <= max_angle:
                v = _proj_variance(cand)
                if v > best_var:
                    best_var = v
                    best_angle = cand

    # Only apply if tilt is noticeable (>= 0.4°) and meaningfully improves alignment
    if abs(best_angle) < 0.4:
        return image, 0.0

    corrected = image.rotate(
        best_angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor="white",
    )
    return corrected, round(best_angle, 2)


def is_blank_page(image: Image.Image, ink_threshold: float = 0.0025) -> bool:
    """Detect whether a scanned page is effectively blank."""
    gray = image.convert("L")
    arr = np.asarray(gray)
    h, w = arr.shape
    my, mx = int(h * 0.07), int(w * 0.07)
    inner = arr[my : h - my, mx : w - mx]
    if inner.size == 0:
        return True
    dark_ratio = float(np.mean(inner < 160))
    return dark_ratio < ink_threshold


def find_adaptive_gutter(
    image: Image.Image,
    min_pct: float = 0.35,
    max_pct: float = 0.65,
) -> int:
    """Find the cleanest vertical whitespace gutter between left and right pages.

    Scans vertical ink density between `min_pct` and `max_pct` of width, finds the
    widest low-ink valley (so off-center folds never slice through text), and picks
    the center of that valley biased gently toward 50% when valleys are wide.
    """
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    # Ignore top/bottom 6% edges where scanner shadows or staples can appear
    body = gray[int(h * 0.06) : int(h * 0.94), :]
    col_ink = np.mean(body < 165, axis=0)

    # Smooth column ink density with a ~1.2% width window
    win = max(9, int(w * 0.012) | 1)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth = np.convolve(col_ink, kernel, mode="same")

    x1 = int(w * min_pct)
    x2 = int(w * max_pct)
    region = smooth[x1:x2]
    if region.size == 0:
        return w // 2

    min_val = float(np.min(region))
    # Identify all columns within a clean whitespace band near the minimum ink level
    low_thresh = max(min_val + 0.0015, 0.003)
    low_mask = region <= low_thresh

    if np.any(low_mask):
        # Find contiguous whitespace runs and pick the widest run (tie-break closest to center)
        best_run = (0, 0)
        best_score = -1.0
        run_start: Optional[int] = None
        center_rel = (w // 2) - x1

        for idx, is_low in enumerate(low_mask):
            if is_low and run_start is None:
                run_start = idx
            elif not is_low and run_start is not None:
                run_end = idx - 1
                run_len = run_end - run_start + 1
                run_mid = (run_start + run_end) / 2.0
                dist_penalty = abs(run_mid - center_rel) / max(w, 1)
                score = run_len - dist_penalty * (w * 0.15)
                if score > best_score:
                    best_score = score
                    best_run = (run_start, run_end)
                run_start = None
        if run_start is not None:
            run_end = len(low_mask) - 1
            run_len = run_end - run_start + 1
            run_mid = (run_start + run_end) / 2.0
            dist_penalty = abs(run_mid - center_rel) / max(w, 1)
            score = run_len - dist_penalty * (w * 0.15)
            if score > best_score:
                best_run = (run_start, run_end)

        gutter_x = x1 + (best_run[0] + best_run[1]) // 2
    else:
        gutter_x = x1 + int(np.argmin(region))

    return int(gutter_x)


def split_spread_adaptive(
    image: Image.Image,
    adaptive: bool = True,
    overlap_px: int = 8,
) -> Tuple[Image.Image, Image.Image, float]:
    """Split a landscape 2-up spread vertically into (left_page, right_page, gutter_pct).

    Adds a tiny `overlap_px` safety buffer on both sides of the gutter so no letter
    near the fold is ever clipped.
    """
    w, h = image.size
    gutter = find_adaptive_gutter(image) if adaptive else (w // 2)
    left_end = min(w, gutter + overlap_px)
    right_start = max(0, gutter - overlap_px)

    left = image.crop((0, 0, left_end, h))
    right = image.crop((right_start, 0, w, h))
    return left, right, round((gutter / max(w, 1)) * 100.0, 1)


def _find_content_bbox(image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """Find the bounding box of real text/content while ignoring sparse dust specks."""
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    dark = gray < 165

    # Ignore extreme 1.5% scanner edge border noise when locating content
    edge_y = max(2, int(h * 0.015))
    edge_x = max(2, int(w * 0.015))
    dark[:edge_y, :] = False
    dark[h - edge_y :, :] = False
    dark[:, :edge_x] = False
    dark[:, w - edge_x :] = False

    # Require a minimum number of dark pixels in a row/col band to ignore isolated specks
    row_counts = dark.sum(axis=1)
    col_counts = dark.sum(axis=0)

    # Smooth counts slightly so thin punctuation/lines stay included
    k = np.ones(7, dtype=np.int32)
    row_smooth = np.convolve(row_counts, k, mode="same")
    col_smooth = np.convolve(col_counts, k, mode="same")

    min_row_ink = max(6, int(w * 0.008))
    min_col_ink = max(6, int(h * 0.006))

    ys = np.where(row_smooth >= min_row_ink)[0]
    xs = np.where(col_smooth >= min_col_ink)[0]
    if ys.size == 0 or xs.size == 0:
        return None

    # Generous padding around detected content so nothing near margins is ever touched
    pad_x = max(16, int(w * 0.025))
    pad_y = max(16, int(h * 0.025))
    x0 = max(0, int(xs[0]) - pad_x)
    x1 = min(w, int(xs[-1]) + pad_x)
    y0 = max(0, int(ys[0]) - pad_y)
    y1 = min(h, int(ys[-1]) + pad_y)
    return (x0, y0, x1, y1)


def frame_to_standard_page(
    image: Image.Image,
    dpi: int = 200,
    margin_pct: float = 0.055,
    portrait_a4: bool = True,
) -> Image.Image:
    """Fit all readable content cleanly inside a uniform A4 canvas with guaranteed margins.

    Prevents text from running off the readable area or getting clipped when
    printing or viewing in PDF readers, and ensures every exported page has
    consistent dimensions.
    """
    # Trim only excessive empty/noisy outer whitespace while keeping 100% of text
    bbox = _find_content_bbox(image)
    content = image.crop(bbox) if bbox is not None else image

    # Standard A4 size in pixels at target DPI (8.27 x 11.69 inches)
    a4_w = int(round(8.27 * dpi))
    a4_h = int(round(11.69 * dpi))

    if portrait_a4 or content.height >= content.width:
        canvas_w, canvas_h = a4_w, a4_h
    else:
        canvas_w, canvas_h = a4_h, a4_w

    mx = int(round(canvas_w * margin_pct))
    my = int(round(canvas_h * margin_pct))
    avail_w = canvas_w - 2 * mx
    avail_h = canvas_h - 2 * my

    cw, ch = content.size
    # Scale to fit inside the readable area without distorting aspect ratio
    scale = min(avail_w / max(cw, 1), avail_h / max(ch, 1))
    # Avoid excessive upscaling of tiny sparse pages (> 1.15x) so text stays crisp
    scale = min(scale, 1.15)

    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = content.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    paste_x = (canvas_w - new_w) // 2
    paste_y = (canvas_h - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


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
    """Score how likely a (left, right) spread is the outer booklet spread [p.4 | p.1]."""
    score = 0.0
    left_blank = is_blank_page(left_img)
    right_blank = is_blank_page(right_img)

    if left_blank and not right_blank:
        score += 6.0

    right_text = "" if right_blank else _quick_snippet(right_img, lang=lang)
    left_text = "" if left_blank else _quick_snippet(left_img, lang=lang)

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


def _finalize_page_image(
    img: Image.Image,
    auto_deskew: bool,
    fit_to_a4: bool,
    dpi: int,
    portrait_a4: bool,
) -> Tuple[Image.Image, float]:
    """Apply optional fine deskew and uniform readable-area A4 framing."""
    angle = 0.0
    if auto_deskew:
        img, angle = deskew_image(img)
    if fit_to_a4:
        img = frame_to_standard_page(img, dpi=dpi, portrait_a4=portrait_a4)
    return img, angle


def process_pdf(
    pdf_bytes: bytes,
    rotation_mode: str = "auto",
    booklet_mode: bool = True,
    booklet_order: str = "auto",
    adaptive_gutter: bool = True,
    auto_deskew: bool = True,
    fit_to_a4: bool = True,
    drop_blank_pages: bool = True,
    dpi: int = 200,
    ocr_lang: str = "eng",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> List[ProcessedPage]:
    """Render, straighten, deskew, optionally split/reorder booklets, and frame to A4."""
    if progress_cb:
        progress_cb("Rendering PDF pages...", 0.05)

    raw_images = render_pdf_to_images(
        pdf_bytes,
        dpi=dpi,
        progress_cb=lambda i, n: progress_cb(
            f"Rendered page {i}/{n}", 0.05 + 0.25 * (i / max(n, 1))
        )
        if progress_cb
        else None,
    )

    # Step 1: Straighten each physical sheet (0/90/180/270°)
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
                0.30 + 0.25 * (sheet_num / max(total_sheets, 1)),
            )

    # Step 2: Non-booklet mode
    if not booklet_mode:
        results: List[ProcessedPage] = []
        for idx, (sheet_num, img, rot) in enumerate(straightened, start=1):
            blank = is_blank_page(img)
            if drop_blank_pages and blank:
                continue
            final_img, angle = _finalize_page_image(
                img,
                auto_deskew=auto_deskew,
                fit_to_a4=fit_to_a4,
                dpi=dpi,
                portrait_a4=False,
            )
            results.append(
                ProcessedPage(
                    page_id=f"s{sheet_num}_full",
                    image=final_img,
                    source_sheet=sheet_num,
                    half="full",
                    applied_rotation=rot,
                    deskew_angle=angle,
                    is_blank=blank,
                    label=f"Sheet {sheet_num}",
                )
            )
            if progress_cb:
                progress_cb(
                    f"Deskewed & framed page {idx}/{total_sheets}",
                    0.55 + 0.45 * (idx / max(total_sheets, 1)),
                )
        return results

    # Step 3: Booklet mode -> adaptive gutter split, ordering, deskew & A4 framing
    results = []
    if booklet_order == "left_right":
        for idx, (sheet_num, img, rot) in enumerate(straightened, start=1):
            if img.width > img.height * 1.1:
                left_img, right_img, g_pct = split_spread_adaptive(img, adaptive=adaptive_gutter)
                for half_name, half_img in (("left", left_img), ("right", right_img)):
                    blank = is_blank_page(half_img)
                    if drop_blank_pages and blank:
                        continue
                    final_img, angle = _finalize_page_image(
                        half_img,
                        auto_deskew=auto_deskew,
                        fit_to_a4=fit_to_a4,
                        dpi=dpi,
                        portrait_a4=True,
                    )
                    results.append(
                        ProcessedPage(
                            page_id=f"s{sheet_num}_{half_name}",
                            image=final_img,
                            source_sheet=sheet_num,
                            half=half_name,
                            applied_rotation=rot,
                            deskew_angle=angle,
                            gutter_pct=g_pct,
                            is_blank=blank,
                            label=f"Sheet {sheet_num} ({half_name.title()})",
                        )
                    )
            else:
                blank = is_blank_page(img)
                if not (drop_blank_pages and blank):
                    final_img, angle = _finalize_page_image(
                        img,
                        auto_deskew=auto_deskew,
                        fit_to_a4=fit_to_a4,
                        dpi=dpi,
                        portrait_a4=True,
                    )
                    results.append(
                        ProcessedPage(
                            page_id=f"s{sheet_num}_full",
                            image=final_img,
                            source_sheet=sheet_num,
                            half="full",
                            applied_rotation=rot,
                            deskew_angle=angle,
                            is_blank=blank,
                            label=f"Sheet {sheet_num}",
                        )
                    )
            if progress_cb:
                progress_cb(
                    f"Split & framed sheet {idx}/{total_sheets}",
                    0.55 + 0.45 * (idx / max(total_sheets, 1)),
                )
        return results

    # Paired 4-page booklet ordering
    pair_count = (total_sheets + 1) // 2
    for pair_idx in range(0, total_sheets, 2):
        booklet_num = (pair_idx // 2) + 1
        s1_num, s1_img, s1_rot = straightened[pair_idx]

        if pair_idx + 1 >= total_sheets:
            if s1_img.width > s1_img.height * 1.1:
                l1, r1, g1 = split_spread_adaptive(s1_img, adaptive=adaptive_gutter)
                for half_name, half_img in (("right", r1), ("left", l1)):
                    blank = is_blank_page(half_img)
                    if not (drop_blank_pages and blank):
                        final_img, angle = _finalize_page_image(
                            half_img,
                            auto_deskew=auto_deskew,
                            fit_to_a4=fit_to_a4,
                            dpi=dpi,
                            portrait_a4=True,
                        )
                        results.append(
                            ProcessedPage(
                                page_id=f"s{s1_num}_{half_name}",
                                image=final_img,
                                source_sheet=s1_num,
                                half=half_name,
                                applied_rotation=s1_rot,
                                deskew_angle=angle,
                                gutter_pct=g1,
                                is_blank=blank,
                                label=f"Booklet {booklet_num} · Sheet {s1_num} ({half_name.title()})",
                            )
                        )
            else:
                blank = is_blank_page(s1_img)
                if not (drop_blank_pages and blank):
                    final_img, angle = _finalize_page_image(
                        s1_img,
                        auto_deskew=auto_deskew,
                        fit_to_a4=fit_to_a4,
                        dpi=dpi,
                        portrait_a4=True,
                    )
                    results.append(
                        ProcessedPage(
                            page_id=f"s{s1_num}_full",
                            image=final_img,
                            source_sheet=s1_num,
                            half="full",
                            applied_rotation=s1_rot,
                            deskew_angle=angle,
                            is_blank=blank,
                            label=f"Booklet {booklet_num} · Sheet {s1_num}",
                        )
                    )
            continue

        s2_num, s2_img, s2_rot = straightened[pair_idx + 1]
        l1, r1, g1 = split_spread_adaptive(s1_img, adaptive=adaptive_gutter)
        l2, r2, g2 = split_spread_adaptive(s2_img, adaptive=adaptive_gutter)

        if booklet_order == "outer_first":
            outer_is_s1 = True
        elif booklet_order == "inner_first":
            outer_is_s1 = False
        else:
            score_s1 = _outer_spread_score(l1, r1, lang=ocr_lang)
            score_s2 = _outer_spread_score(l2, r2, lang=ocr_lang)
            outer_is_s1 = score_s1 >= score_s2

        if outer_is_s1:
            ordered_quad = [
                (s1_num, s1_rot, g1, "right", r1, 1),
                (s2_num, s2_rot, g2, "left", l2, 2),
                (s2_num, s2_rot, g2, "right", r2, 3),
                (s1_num, s1_rot, g1, "left", l1, 4),
            ]
        else:
            ordered_quad = [
                (s2_num, s2_rot, g2, "right", r2, 1),
                (s1_num, s1_rot, g1, "left", l1, 2),
                (s1_num, s1_rot, g1, "right", r1, 3),
                (s2_num, s2_rot, g2, "left", l2, 4),
            ]

        for sh_num, sh_rot, g_pct, half_name, half_img, b_page in ordered_quad:
            blank = is_blank_page(half_img)
            if drop_blank_pages and blank:
                continue
            final_img, angle = _finalize_page_image(
                half_img,
                auto_deskew=auto_deskew,
                fit_to_a4=fit_to_a4,
                dpi=dpi,
                portrait_a4=True,
            )
            results.append(
                ProcessedPage(
                    page_id=f"b{booklet_num}_p{b_page}_s{sh_num}_{half_name}",
                    image=final_img,
                    source_sheet=sh_num,
                    half=half_name,
                    applied_rotation=sh_rot,
                    deskew_angle=angle,
                    gutter_pct=g_pct,
                    is_blank=blank,
                    label=f"Booklet {booklet_num} · p.{b_page} (Sheet {sh_num} {half_name.title()})",
                )
            )

        if progress_cb:
            progress_cb(
                f"Ordered & framed booklet {booklet_num}/{pair_count}",
                0.55 + 0.45 * (booklet_num / max(pair_count, 1)),
            )

    return results


def build_searchable_pdf_and_text(
    pages: List[ProcessedPage],
    ocr_lang: str = "eng",
    dpi: int = 200,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[bytes, str]:
    """Run Tesseract OCR on included pages, returning (searchable_pdf_bytes, full_text).

    Passes `--dpi <dpi>` to Tesseract so the output PDF has exact physical A4
    page dimensions (595 x 842 pt) instead of oversized 70-DPI pages.
    """
    active_pages = [p for p in pages if p.include]
    writer = PdfWriter()
    text_sections: List[str] = []
    total = len(active_pages)
    tess_cfg = f"--dpi {dpi}"

    for idx, page in enumerate(active_pages, start=1):
        pdf_page_bytes = pytesseract.image_to_pdf_or_hocr(
            page.image,
            lang=ocr_lang,
            config=tess_cfg,
            extension="pdf",
        )
        reader = PdfReader(io.BytesIO(pdf_page_bytes))
        for pdf_page in reader.pages:
            writer.add_page(pdf_page)

        extracted = pytesseract.image_to_string(
            page.image,
            lang=ocr_lang,
            config=tess_cfg,
        ).strip()
        page.ocr_text = extracted
        header = f"===== Page {idx} | {page.label} ====="
        text_sections.append(f"{header}\n{extracted}")

        if progress_cb:
            progress_cb(idx, total)

    output_buf = io.BytesIO()
    writer.write(output_buf)
    return output_buf.getvalue(), "\n\n".join(text_sections)
