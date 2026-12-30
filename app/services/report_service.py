"""Real PDF / TXT / CSV health report parsing service (no simulated OCR)."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import pdfplumber
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


class UnsupportedReportError(ValueError):
    """Raised when an uploaded report format is unsupported."""


class ReportTooLargeError(ValueError):
    """Raised when an uploaded file exceeds the configured byte limit."""


def sanitize_filename(filename: str | None) -> str:
    base = Path(filename or "report.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip()
    return (cleaned or "report.txt")[:255]


def _extract_pdf_text(data: bytes) -> str:
    chunks: list[str] = []
    try:
        reader = PdfReader(io.BytesIO(data))
        for page in reader.pages[:10]:
            text = page.extract_text() or ""
            if text.strip():
                chunks.append(text)
    except Exception:
        chunks = []

    if not chunks:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages[:10]:
                text = page.extract_text() or ""
                if text.strip():
                    chunks.append(text)

    return "\n".join(chunks).strip()


def _extract_csv_text(data: bytes) -> str:
    decoded = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    lines = []
    for idx, row in enumerate(reader):
        if idx >= 100:
            break
        if row:
            lines.append(": ".join(cell.strip() for cell in row if cell.strip()))
    return "\n".join(lines).strip()


def _search_number(text: str, patterns: list[str], min_val: float, max_val: float) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                if min_val <= val <= max_val:
                    return round(val, 2)
            except (ValueError, IndexError):
                continue
    return None


def extract_health_metrics(text: str) -> tuple[dict[str, Any], str | None]:
    """Extract structured risk-model parameters using transparent regex rules."""
    metrics: dict[str, Any] = {}

    age = _search_number(
        text,
        [r"\bage\s*[:=\-]?\s*(\d{1,3})\b", r"\b(\d{1,3})\s*(?:years?|yrs?)\s*old\b"],
        1,
        120,
    )
    if age is not None:
        metrics["age"] = int(age)

    glucose = _search_number(
        text,
        [
            r"(?:fasting\s*)?(?:blood\s*)?(?:glucose|sugar|fbs)\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)\b",
        ],
        20,
        600,
    )
    if glucose is not None:
        metrics["glucose"] = glucose

    bmi = _search_number(
        text,
        [r"\bbmi\s*[:=\-]?\s*(\d{2}(?:\.\d+)?)\b", r"body\s*mass\s*index\s*[:=\-]?\s*(\d{2}(?:\.\d+)?)\b"],
        10,
        80,
    )
    height = _search_number(
        text,
        [r"\bheight\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:cm)?\b"],
        80,
        250,
    )
    weight = _search_number(
        text,
        [r"\bweight\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:kg)?\b"],
        20,
        350,
    )
    if height is not None:
        metrics["height"] = height
    if weight is not None:
        metrics["weight"] = weight
    if bmi is None and height is not None and weight is not None:
        height_m = height / 100.0
        bmi = round(weight / (height_m ** 2), 2)
    if bmi is not None:
        metrics["bmi"] = bmi

    cognitive = _search_number(
        text,
        [
            r"(?:cognitive\s*(?:test\s*)?score|mmse)\s*[:=\-]?\s*(\d{1,3})\b",
        ],
        0,
        100,
    )
    if cognitive is not None:
        metrics["cognitive_test_score"] = int(cognitive)

    dpf = _search_number(
        text,
        [r"(?:diabetes\s*pedigree(?:\s*function)?|dpf)\s*[:=\-]?\s*(\d(?:\.\d+)?)\b"],
        0.0,
        5.0,
    )
    if dpf is not None:
        metrics["diabetes_pedigree_function"] = dpf

    activity = _search_number(
        text,
        [r"physical\s*activity\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)\b"],
        0,
        168,
    )
    if activity is not None:
        metrics["physical_activity"] = activity

    alcohol = _search_number(
        text,
        [r"alcohol(?:\s*intake)?\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)\b"],
        0,
        200,
    )
    if alcohol is not None:
        metrics["alcohol_intake"] = alcohol

    gender_match = re.search(r"\b(?:gender|sex)\s*[:=\-]?\s*(male|female)\b", text, flags=re.IGNORECASE)
    if gender_match:
        metrics["gender"] = gender_match.group(1).capitalize()

    if re.search(r"\bnon[\s-]?smoker\b|\bsmoking\s*[:=\-]?\s*no\b", text, flags=re.IGNORECASE):
        metrics["smoking"] = "No"
    elif re.search(r"\bsmoking\s*[:=\-]?\s*yes\b|\bcurrent\s*smoker\b", text, flags=re.IGNORECASE):
        metrics["smoking"] = "Yes"

    apoe_match = re.search(r"apoe[\s\-]*(?:e4|ε4)(?:\s*allele)?\s*[:=\-]?\s*(yes|no|positive|negative)", text, flags=re.IGNORECASE)
    if apoe_match:
        val = apoe_match.group(1).lower()
        metrics["genetic_risk_apoe4"] = "Yes" if val in ("yes", "positive") else "No"

    cancer_hist = re.search(r"cancer\s*history\s*[:=\-]?\s*(yes|no)", text, flags=re.IGNORECASE)
    if cancer_hist:
        metrics["cancer_history"] = cancer_hist.group(1).capitalize()

    genetic_level = re.search(r"genetic\s*risk\s*[:=\-]?\s*(none|low|high)", text, flags=re.IGNORECASE)
    if genetic_level:
        metrics["genetic_risk"] = genetic_level.group(1).capitalize()

    fam_alz = re.search(r"family\s*history(?:\s*of\s*alzheimer['’]?s)?\s*[:=\-]?\s*(yes|no)", text, flags=re.IGNORECASE)
    if fam_alz:
        metrics["family_history"] = fam_alz.group(1).capitalize()

    # Suggest the best matching screening form
    suggested: str | None = None
    if any(k in metrics for k in ("cognitive_test_score", "genetic_risk_apoe4", "family_history")):
        suggested = "alzheimers"
    elif any(k in metrics for k in ("smoking", "cancer_history", "genetic_risk", "alcohol_intake", "physical_activity")):
        suggested = "cancer"
    elif any(k in metrics for k in ("glucose", "diabetes_pedigree_function", "bmi")):
        suggested = "diabetes"

    return metrics, suggested


def parse_report_file(filename: str | None, data: bytes, max_bytes: int) -> dict[str, Any]:
    if len(data) > max_bytes:
        raise ReportTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        raise UnsupportedReportError(
            "Image OCR (Tesseract) is not installed on this server yet. "
            "Please upload a text-based PDF, TXT, or CSV report, or enter values directly."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedReportError(
            f"Unsupported file type '{ext or 'unknown'}'. Upload a .pdf, .txt, or .csv file."
        )

    if ext == ".pdf":
        text = _extract_pdf_text(data)
    elif ext == ".csv":
        text = _extract_csv_text(data)
    else:
        text = data.decode("utf-8", errors="replace").strip()

    metrics, suggested_disease = extract_health_metrics(text)
    return {
        "filename": safe_name,
        "file_type": ext.lstrip("."),
        "extracted_text_preview": text[:2000],
        "extracted_metrics": metrics,
        "suggested_disease": suggested_disease,
    }
