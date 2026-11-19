
import pymupdf

pdf_path = "sample_paper.pdf"
output_path = "sample.txt"

doc = pymupdf.open(pdf_path)

with open(output_path, "w", encoding="utf-8") as f:
    for page_num, page in enumerate(doc, start=1):
        f.write(f"\n\n--- Page {page_num} ---\n\n")
        f.write(page.get_text("text"))

doc.close()

print(f"PDF text successfully extracted to {output_path}")
