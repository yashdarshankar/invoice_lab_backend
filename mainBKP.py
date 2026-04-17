from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any
import io
import json
import os
import re
import logging

from dotenv import load_dotenv
from pdf2image import convert_from_bytes
from pdfminer.high_level import extract_text as extract_text_pdf
import pytesseract

from mistralai import Mistral  # new SDK style

# ---------------------------------------------------
# ✅ Setup
# ---------------------------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Mistral API Setup
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    raise RuntimeError("❌ MISTRAL_API_KEY not found in environment variables")

mistral_client = Mistral(api_key=MISTRAL_API_KEY)

# ---------------------------------------------------
# ✅ Utility Functions
# ---------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a normal (non-scanned) PDF."""
    with io.BytesIO(file_bytes) as pdf_stream:
        text = extract_text_pdf(pdf_stream)
    return text.strip()

def extract_text_from_image_pdf(file_bytes: bytes) -> str:
    """Convert scanned PDF pages to images and extract via OCR."""
    images = convert_from_bytes(file_bytes)
    text = ""
    for i, img in enumerate(images):
        page_text = pytesseract.image_to_string(img)
        text += f"\n\n--- Page {i+1} ---\n\n{page_text}"
    return text.strip()

def ask_mistral_for_invoice_data(text: str) -> Dict[str, Any]:
    """Use Mistral to extract JSON structured invoice data."""
    prompt = f"""
    You are an invoice data extractor.

    Extract the following structured data in pure JSON format with this schema:

    {{
        "Invoice Number": "",
        "Invoice Date": "",
        "Vendor Name": "",
        "Vendor GSTIN": "",
        "Buyer Name": "",
        "Line Items": [
            {{
                "Description": "",
                "Quantity": "",
                "Rate": "",
                "Amount": ""
            }}
        ],
        "Basic Amount": "",
        "GST Amount": "",
        "Total Amount": "",
        "Net Amount": ""
    }}

    Always return minified valid JSON. Missing fields should be empty strings.

    Text:
    {text}
    """

    resp = mistral_client.chat.complete(
        model="mistral-medium",
        messages=[
            {"role": "system", "content": "You are an expert in structured invoice data extraction."},
            {"role": "user", "content": prompt},
        ]
    )

    content = resp.choices[0].message.content.strip()
    # strip markdown code fences if present
    content = content.strip("```json").strip("```").strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        logging.error("Invalid JSON from Mistral:\n" + content)
        raise HTTPException(status_code=500, detail="Mistral returned invalid JSON format.")

def fallback_extract(text: str) -> Dict[str, Any]:
    """Regex-based fallback extraction."""
    patterns = {
        "Invoice Number": r"Invoice Number[:\s]+(\S+)",
        "Invoice Date": r"Invoice Date[:\s]+([\d/.-]+)",
        "Vendor Name": r"Vendor Name[:\s]+(.+)",
        "Vendor GSTIN": r"Vendor GSTIN[:\s]+([A-Z0-9]+)",
        "Buyer Name": r"Buyer Name[:\s]+(.+)",
        "Basic Amount": r"Basic Amount[:\s₹]+([\d,.\s]+)",
        "GST Amount": r"GST Amount[:\s₹]+([\d,.\s]+)",
        "Total Amount": r"Total Amount[:\s₹]+([\d,.\s]+)",
        "Net Amount": r"Net Amount[:\s₹]+([\d,.\s]+)",
    }

    result = {}
    for field, pat in patterns.items():
        m = re.search(pat, text)
        result[field] = m.group(1).strip() if m else ""

    # Extract line items
    line_items = []
    item_pat = re.compile(
        r"Description\s*(.*?)\s*Quantity\s*([\d.]+)\s*Rate\s*([\d.,]+)\s*Amount[:\s₹]*([\d.,]+)",
        re.IGNORECASE
    )
    for desc, qty, rate, amt in item_pat.findall(text):
        line_items.append({
            "Description": desc.strip(),
            "Quantity": qty.strip(),
            "Rate": rate.strip(),
            "Amount": amt.strip()
        })
    result["Line Items"] = line_items

    return result

# ---------------------------------------------------
# ✅ API Endpoint
# ---------------------------------------------------
@app.post("/extract")
async def extract(file: UploadFile):
    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        file_bytes = await file.read()

        # Try normal text extraction
        text = extract_text_from_pdf(file_bytes)

        # If empty, fallback to OCR
        if not text.strip():
            logging.info("No text found, using OCR fallback")
            text = extract_text_from_image_pdf(file_bytes)

        if not text:
            raise HTTPException(status_code=400, detail="Unable to extract text from PDF.")

        try:
            extracted = ask_mistral_for_invoice_data(text)
        except Exception as e:
            logging.warning(f"Mistral failed: {e}")
            extracted = fallback_extract(text)

        return JSONResponse(
            content={
                "filename": file.filename,
                "status": "success",
                "field_count": len(extracted),
                "extracted_fields": extracted,
            }
        )

    except Exception as e:
        logging.error(f"Error processing file: {e}")
        raise HTTPException(status_code=500, detail=str(e))
