from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import logging
import re
import os
from pathlib import Path
import tempfile
import magic  # python-magic for content type detection

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("OcrService")

app = FastAPI(title="OCR Microservice for Scanned PDFs")

@app.post("/extract-text")
async def extract_text(file: UploadFile):
    """
    Extract text from a PDF file, using OCR for scanned pages.
    """
    logger.info(f"Received file: {file.filename}")
    
    # Read file content to check MIME type
    content = await file.read()
    mime_type = magic.from_buffer(content, mime=True)
    if mime_type != "application/pdf":
        logger.error(f"Invalid file type: {file.filename}, MIME type: {mime_type}")
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        # Create temporary file with .pdf extension
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name

        logger.info(f"Processing PDF: {temp_file_path}")

        # Open PDF with PyMuPDF
        try:
            pdf_doc = fitz.open(temp_file_path)
        except Exception as e:
            logger.error(f"Failed to open PDF: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to open PDF: {str(e)}")

        extracted_text = []
        logger.info(f"PDF has {pdf_doc.page_count} pages")

        for page_num in range(pdf_doc.page_count):
            logger.info(f"Processing page {page_num + 1}")
            page = pdf_doc[page_num]
            
            # Try to extract text directly
            text = page.get_text().strip()
            if text:
                logger.info(f"Extracting text from page {page_num + 1} directly")
                # Clean up text
                text = re.sub(r"(\n\s*)+\n", "\n\n", text)
                text = re.sub(r"(?<=\w)\s+(?=[A-Z][a-z])", "\n\n", text)
                extracted_text.append(text)
            else:
                logger.info(f"Rendering page {page_num + 1} to image for OCR")
                try:
                    # Render page to image
                    pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))  # 300 DPI
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    
                    # Perform OCR
                    ocr_text = pytesseract.image_to_string(img, lang="eng")
                    if ocr_text.strip():
                        logger.info(f"Extracted text from page {page_num + 1} via OCR")
                        # Clean up OCR text
                        ocr_text = re.sub(r"(\n\s*)+\n", "\n\n", ocr_text)
                        ocr_text = re.sub(r"(?<=\w)\s+(?=[A-Z][a-z])", "\n\n", ocr_text)
                        extracted_text.append(ocr_text)
                    else:
                        logger.warning(f"No text extracted from page {page_num + 1} via OCR")
                        extracted_text.append(f"[OCR Error: No text extracted from page {page_num + 1}]")
                except Exception as e:
                    logger.error(f"Failed to process page {page_num + 1}: {str(e)}")
                    extracted_text.append(f"[OCR Error: Failed to process page {page_num + 1} - {str(e)}]")

        pdf_doc.close()
        os.unlink(temp_file_path)  # Delete temp file
        logger.info(f"Completed OCR for {file.filename}")

        # Combine and clean extracted text
        result = "\n\n".join([t.strip() for t in extracted_text if t.strip()])
        if not result:
            result = "[OCR Error: No text extracted from any page]"
        
        return JSONResponse(content={"text": result})
    
    except Exception as e:
        logger.error(f"OCR failed for {file.filename}: {str(e)}")
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
        raise HTTPException(status_code=500, detail=f"OCR failed: {str(e)}")