import argparse
import logging
import json
import hashlib
import re
import pathlib
from pathlib import Path
from typing import List,Dict
from src.extract import smart_extract
from src.preprocess import clean_text, fast_clean_text


def extract_text(pdf_path: pathlib.Path):
    raw_text = smart_extract(pdf_path)
    parsed_text = fast_clean_text(raw_text)
    return parsed_text


def generate_document_id(doc_text):
    """Generates a stable, short MD5 hash for the document ID."""
    hash_object = hashlib.md5(doc_text.encode('utf-8'))
    return hash_object.hexdigest()[:8]

def load_pdfs(pdf_dir: pathlib.Path,doc_type) -> List[Dict]:
    """Read every PDF in pdf_dir and return a list of dicts."""
    docs = []
    for p in pdf_dir.glob("*.pdf"):
        text = extract_text(p)
        doc_id = generate_document_id(text)
        docs.append({
            "source": p.name,
            "doc_id":doc_id,
            "content": text,
            "doc_type": doc_type
        })
    return docs




def main():
    data = "raw/"
    pdfs = {}

    folders = [f.name for f in Path(data).iterdir() if f.is_dir()]
    for sub_data_type in folders:
        sub_data_path = Path(data + sub_data_type)
        docs = load_pdfs(sub_data_path,sub_data_type)
        pdfs[sub_data_type] = docs


    with open("data.json", "w") as f:
        json.dump(pdfs, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from PDFs and save as JSON.")
    parser.add_argument("--pdf_dir", type=str, default="raw/", help="Directory containing PDF files.")
    parser.add_argument("--output_file", type=str, default="data.json", help="Output JSON file path.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
    