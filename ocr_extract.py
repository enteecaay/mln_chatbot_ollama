from pdf2image import convert_from_path
import pytesseract

def ocr_pdf(path):
    pages = convert_from_path(path, dpi=300)
    full_text = ""

    for i, page in enumerate(pages):
        text = pytesseract.image_to_string(page, lang="vie")
        full_text += text + "\n"
        print(f"OCR page {i+1}/{len(pages)}")

    return full_text

text = ocr_pdf("chienkhurungsac.pdf")

with open("chienkhurungsac.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Done OCR!")