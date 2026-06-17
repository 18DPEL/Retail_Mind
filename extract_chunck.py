import PyPDF2
import docx
import csv
import io
from pathlib import Path
from typing import List


def extract_text(file_path: Path) -> str:
    """
    Detects file type, extracts text, and cleans it for the AI context.
    """
    suffix = file_path.suffix.lower()
    raw_text = ""
    
    try:
        if suffix == '.pdf':
            raw_text = _extract_from_pdf(file_path)
        elif suffix == '.docx':
            raw_text = _extract_from_docx(file_path)
        elif suffix == '.csv':
            raw_text = _extract_from_csv(file_path)
        elif suffix == '.txt':
            raw_text = _extract_from_txt(file_path)
        elif suffix == '.xlsx':
            raw_text = _extract_from_xlsx(file_path)
        elif suffix == '.xls':
            raw_text = _extract_from_xls(file_path)
        else:
            print(f"Unsupported file type: {suffix}")
            return ""
        
        # Clean the text before returning
        return _clean_text(raw_text)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return ""

   
def _clean_text(text: str) -> str:
    """
    Removes 'noise' from extracted text:
    - Normalizes multiple spaces/newlines
    - Removes bullet point symbols at start of lines
    - Strips leading/trailing whitespace
    """
    import re
    if not text:
        return ""

    # 1. Remove bullet points and list markers from the start of lines
    # Matches: •, *, -, ■, 1., 2. at the start of a line
    text = re.sub(r'^\s*[•\*■\-\d+\.]+\s*', '', text, flags=re.MULTILINE)

    # 2. Normalize whitespace (collapses multiple spaces)
    text = re.sub(r' +', ' ', text)

    # 3. Consolidate extra newlines (max 2 consecutive)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 4. Remove other common 'garbage' characters from extractions
    text = text.replace('\x00', '') # Null bytes
    
    return text.strip()

def _extract_from_pdf(pdf_path: Path) -> str:
    """Extract text from PDF using PyPDF2."""
    text = ""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    print("--------",text)
    return text


def _extract_from_docx(docx_path: Path) -> str:
    """Extract text from Word document using python-docx."""
    doc = docx.Document(docx_path)
    return "\n".join([para.text for para in doc.paragraphs])


def _extract_from_csv(csv_path: Path) -> str:
    """Extract text from CSV and format it as readable rows."""
    text = ""
    with open(csv_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        for row in reader:
            text += " ".join(row) + "\n"
    return text


def _extract_from_txt(txt_path: Path) -> str:
    """Extract text from plain text file."""
    return txt_path.read_text(encoding='utf-8', errors='ignore')


def _extract_from_xlsx(xlsx_path: Path) -> str:
    """Extract text from Excel file (.xlsx) using openpyxl."""
    import openpyxl
    text = ""
    try:
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            text += f"Sheet: {sheet_name}\n"
            for row in sheet.iter_rows(values_only=True):
                if any(row):  # If there is at least one non-empty cell in the row
                    row_text = " ".join([str(val) if val is not None else "" for val in row])
                    text += row_text.strip() + "\n"
            text += "\n"
    except Exception as e:
        print(f"Error reading xlsx file {xlsx_path}: {e}")
    return text


def _extract_from_xls(xls_path: Path) -> str:
    """Extract text from legacy Excel file (.xls) using xlrd."""
    import xlrd
    text = ""
    try:
        wb = xlrd.open_workbook(xls_path)
        for sheet_index in range(wb.nsheets):
            sheet = wb.sheet_by_index(sheet_index)
            text += f"Sheet: {sheet.name}\n"
            for row_idx in range(sheet.nrows):
                row = sheet.row_values(row_idx)
                if any(row):
                    row_text = " ".join([str(val) if val is not None else "" for val in row])
                    text += row_text.strip() + "\n"
            text += "\n"
    except Exception as e:
        print(f"Error reading xls file {xls_path}: {e}")
    return text


    

def process_document(file_path: str):
    text = extract_text(Path(file_path))
    return text

if __name__ == "__main__":
    content = process_document(r"C:\Users\BeasDeveloper\Downloads\Blacktop-ChatGPT-QA-043025.txt")
    print(content)