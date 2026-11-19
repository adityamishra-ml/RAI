# from docling.document_converter import DocumentConverter

# converter = DocumentConverter()
# result = converter.convert("sample_paper.pdf")

# markdown_content = result.document.export_to_markdown()

# with open("sample_docling.md", "w", encoding="utf-8") as f:
#     f.write(markdown_content)


from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

# Configure PDF pipeline
pipeline_options = PdfPipelineOptions()

# Enable mathematical formula recognition
pipeline_options.do_formula_enrichment = True

# Configure converter
converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

# Convert PDF
result = converter.convert("sample_paper.pdf")

# Export to Markdown
markdown_content = result.document.export_to_markdown()

# Save Markdown
with open("sample_paper.md", "w", encoding="utf-8") as f:
    f.write(markdown_content)

print("PDF successfully converted to Markdown!")
