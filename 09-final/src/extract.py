import logging
from pathlib import Path
from typing import Dict

import pypdf
from pdfminer.high_level import extract_text as pdfminer_extract
from pdf2image import convert_from_path
import pytesseract
from tqdm.auto import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s: %(message)s")


def _open_reader(pdf_path: Path) -> pypdf.PdfReader:
    """Open a PDF, handling a possible blank‑password encryption."""
    reader = pypdf.PdfReader(str(pdf_path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")          # many Kaggle PDFs use an empty password
            logging.info(f"Decrypted {pdf_path.name} with blank password")
        except Exception as e:
            logging.warning(f"Could not decrypt {pdf_path.name}: {e}")
    return reader


def _extract_with_pypdf(pdf_path: Path) -> str:
    """Fastest method – uses the built‑in text layer."""
    try:
        reader = _open_reader(pdf_path)
        txt = "\n".join(page.extract_text() or "" for page in reader.pages)
        return txt.strip()
    except Exception as e:
        logging.debug(f"pypdf failed on {pdf_path.name}: {e}")
        return ""


def _extract_with_pdfminer(pdf_path: Path) -> str:
    """pdfminer can sometimes read streams pypdf misses."""
    try:
        txt = pdfminer_extract(str(pdf_path))
        return txt.strip() if txt else ""
    except Exception as e:
        logging.debug(f"pdfminer failed on {pdf_path.name}: {e}")
        return ""


def _ocr_pdf(pdf_path: Path, dpi: int = 300) -> str:
    """Last‑resort OCR – works on image‑only PDFs."""
    try:
        images = convert_from_path(str(pdf_path), dpi=dpi, fmt="png")
        page_texts = []
        for i, img in enumerate(tqdm(images,
                                     desc=f"OCR {pdf_path.name}",
                                     leave=False)):
            # Simple preprocessing – grayscale + binary threshold improves accuracy
            img = img.convert("L")
            # Uncomment the next line if you see a lot of noise:
            # img = img.point(lambda x: 0 if x < 140 else 255, "1")
            txt = pytesseract.image_to_string(img, lang="eng")
            page_texts.append(txt.strip())
        return "\n\n--- Page Break ---\n\n".join(page_texts).strip()
    except Exception as e:
        logging.error(f"OCR failed on {pdf_path.name}: {e}")
        return ""


def smart_extract(pdf_path: Path) -> str:
    """
    Try extraction methods in order:
        1️⃣ pypdf
        2️⃣ pdfminer
        3️⃣ OCR
    Returns extracted text (may be empty if everything fails).
    """
    # 1️⃣ pypdf
    txt = _extract_with_pypdf(pdf_path)
    if txt:
        logging.info(f"Extracted {pdf_path.name} with pypdf "
                     f"({len(txt.split())} words)")
        return txt

    # 2️⃣ pdfminer
    txt = _extract_with_pdfminer(pdf_path)
    if txt:
        logging.info(f"Extracted {pdf_path.name} with pdfminer "
                     f"({len(txt.split())} words)")
        return txt

    # 3️⃣ OCR (slowest but most reliable for scans)
    logging.info(f"Falling back to OCR for {pdf_path.name}")
    return _ocr_pdf(pdf_path)


def extract_folder(folder: Path) -> Dict[Path, str]:
    """
    Walk `folder` recursively, extract text from every *.pdf* file,
    and return a mapping {pdf_path: extracted_text}.
    """
    results = {}
    pdf_files = list(folder.rglob("*.pdf"))
    if not pdf_files:
        logging.warning(f"No PDF files found under {folder}")
        return results

    for pdf_path in pdf_files[:5]:
        try:
            text = smart_extract(pdf_path)
            results[pdf_path] = text
        except PermissionError as pe:
            logging.error(f"Permission error on {pdf_path}: {pe}")
        except Exception as exc:
            logging.error(f"Unexpected error on {pdf_path}: {exc}")

    return results

def _write_txt(txt: str, src_path: Path, out_root: Path) -> Path:
    """
    Write `txt` to a .txt file that mirrors the source folder structure.
    Returns the path of the written file.
    """
    # Preserve the sub‑directory tree (e.g. Accountant/0.pdf → Accountant/0.txt)
    rel_path = src_path.relative_to(src_path.parents[1])   # drop the top “resume_pdfs”
    out_path = out_root / rel_path.with_suffix(".txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return out_path