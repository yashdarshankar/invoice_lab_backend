from fastapi import FastAPI, UploadFile, HTTPException, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any, List, Optional
from pydantic import BaseModel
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

def ask_mistral_for_invoice_data(text: str, custom_fields: Optional[List[str]] = None) -> Dict[str, Any]:
    """Use Mistral to extract JSON structured invoice data, plus optional custom fields."""
    base_schema = {
        "Invoice Number": "",
        "Invoice Date": "",
        "Vendor Name": "",
        "Vendor GSTIN": "",
        "Buyer Name": "",
        "Line Items": [
            {
                "Description": "",
                "Quantity": "",
                "Rate": "",
                "Amount": "",
            }
        ],
        "Basic Amount": "",
        "GST Amount": "",
        "Total Amount": "",
        "Net Amount": "",
    }

    schema = dict(base_schema)
    if custom_fields:
        for f in custom_fields:
            if isinstance(f, str) and f.strip() and f not in schema:
                schema[f] = ""

    schema_str = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))

    prompt = f"""
    You are an invoice data extractor.

    Extract the following structured data in pure JSON format with this schema:

    {schema_str}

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
async def extract(
    file: List[UploadFile] = File(...),
    field_list: Optional[str] = Form(None),
):
    try:
        results = []
        multiple = len(file) > 1

        # Parse custom fields from form data (JSON array or comma-separated string)
        custom_fields: Optional[List[str]] = None
        if field_list:
            try:
                parsed = json.loads(field_list)
                if isinstance(parsed, list):
                    custom_fields = [str(x) for x in parsed if isinstance(x, (str, int, float))]
                elif isinstance(parsed, str):
                    custom_fields = [s.strip() for s in parsed.split(",") if s.strip()]
            except json.JSONDecodeError:
                custom_fields = [s.strip() for s in field_list.split(",") if s.strip()]

        for f in file:
            try:
                if not f.filename.lower().endswith(".pdf"):
                    if multiple:
                        results.append({
                            "filename": f.filename,
                            "status": "error",
                            "error": "Only PDF files are supported.",
                        })
                        continue
                    raise HTTPException(status_code=400, detail="Only PDF files are supported.")

                file_bytes = await f.read()

                text = extract_text_from_pdf(file_bytes)

                if not text.strip():
                    logging.info("No text found, using OCR fallback")
                    text = extract_text_from_image_pdf(file_bytes)

                if not text:
                    if multiple:
                        results.append({
                            "filename": f.filename,
                            "status": "error",
                            "error": "Unable to extract text from PDF.",
                        })
                        continue
                    raise HTTPException(status_code=400, detail="Unable to extract text from PDF.")

                try:
                    extracted = ask_mistral_for_invoice_data(text, custom_fields)
                except Exception as e:
                    logging.warning(f"Mistral failed: {e}")
                    extracted = fallback_extract(text)
                    # Ensure custom fields exist even on fallback
                    if custom_fields:
                        for cf in custom_fields:
                            if isinstance(cf, str) and cf.strip():
                                extracted.setdefault(cf, "")

                results.append({
                    "filename": f.filename,
                    "status": "success",
                    "field_count": len(extracted),
                    "extracted_fields": extracted,
                })
            except HTTPException:
                raise
            except Exception as e:
                logging.error(f"Error processing file {getattr(f, 'filename', '<unknown>')}: {e}")
                if multiple:
                    results.append({
                        "filename": getattr(f, "filename", ""),
                        "status": "error",
                        "error": str(e),
                    })
                else:
                    raise HTTPException(status_code=500, detail=str(e))
        if not multiple and results:
            return JSONResponse(content=results[0])

        return JSONResponse(content={"results": results})

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error processing file: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------------------------------
# ✅ Chatbot Endpoint
# ---------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    workbook_name: Optional[str] = None
    invoices: Optional[List[Dict[str, Any]]] = None  # list of extracted invoice dicts
    context: Optional[Dict[str, Any]] = None         # any extra context


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        # Build a concise context summary to keep token usage low
        ctx_lines: List[str] = []
        if req.workbook_name:
            ctx_lines.append(f"Workbook: {req.workbook_name}")

        if req.context:
            # include a few key-value pairs
            extras = []
            for k, v in list(req.context.items())[:10]:
                val = str(v)
                if len(val) > 120:
                    val = val[:117] + "..."
                extras.append(f"{k}: {val}")
            if extras:
                ctx_lines.append("Extra Context: " + "; ".join(extras))

        if req.invoices:
            # summarize up to first 3 invoices with key fields
            summaries = []
            for inv in req.invoices[:3]:
                inv_no = str(inv.get("Invoice Number") or inv.get("invoice_number") or "")
                date = str(inv.get("Invoice Date") or inv.get("invoice_date") or "")
                vendor = str(inv.get("Vendor Name") or inv.get("vendor_name") or "")
                total = str(inv.get("Total Amount") or inv.get("total_amount") or "")
                summaries.append(f"[#{inv_no} | {date} | {vendor} | Total: {total}]")
            if summaries:
                ctx_lines.append("Invoices: " + " ".join(summaries))

        context_block = "\n".join(ctx_lines) if ctx_lines else "(no additional context)"

        prompt = f"""
You are a helpful assistant inside an invoice extraction app. Use the provided context where relevant and answer concisely.

Context:
{context_block}

User message:
{req.message}
"""

        resp = mistral_client.chat.complete(
            model="mistral-medium",
            messages=[
                {"role": "system", "content": "You assist users working with invoices and workbooks. Be concise and precise."},
                {"role": "user", "content": prompt},
            ],
        )

        reply = resp.choices[0].message.content.strip()
        return {"reply": reply}

    except Exception as e:
        logging.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
