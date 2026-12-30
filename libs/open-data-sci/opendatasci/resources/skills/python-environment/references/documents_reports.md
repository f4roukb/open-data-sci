# Python Environment — Documents and Reports

Reading data out of documents, and writing results where the user wants them. Excel files are covered in Data Science Core.

### python-docx
- When: writing or reading Word documents (`.docx`): headings, tables, pictures
- Package: `python-docx` (import `docx`)
- Docs: https://python-docx.readthedocs.io/en/latest/
- Popular extras: none

### python-pptx
- When: writing or reading PowerPoint slides (`.pptx`), native charts included
- Package: `python-pptx` (import `pptx`)
- Docs: https://python-pptx.readthedocs.io/en/latest/
- Popular extras: none

### ReportLab
- When: laying out a PDF report from scratch, with tables and figures
- Package: `reportlab` (import `reportlab`) — needs approval
- Docs: https://docs.reportlab.com/
- Popular extras: none in common use

### pdfplumber
- When: extracting tables and positioned text from a PDF; the first choice for data in PDFs
- Package: `pdfplumber` (import `pdfplumber`) — needs approval
- Docs: https://github.com/jsvine/pdfplumber
- Popular extras: none

### pypdf
- When: splitting, merging, rotating and reading the text of PDFs, in pure Python
- Package: `pypdf` (import `pypdf`)
- Docs: https://pypdf.readthedocs.io/en/stable/
- Popular extras: `crypto` (encrypted files), `image`

### PyMuPDF
- When: fast text extraction from many PDFs, and rendering pages as images, e.g. scans to look at or run OCR on
- Package: `pymupdf` (import `pymupdf`) — needs approval; AGPL licence: tell a user who will ship code that uses it
- Docs: https://pymupdf.readthedocs.io/en/latest/
- Popular extras: none

### Jinja
- When: filling an HTML, Markdown or SQL template with results
- Package: `jinja2` (import `jinja2`)
- Docs: https://jinja.palletsprojects.com/en/stable/
- Popular extras: none in common use

### tabulate
- When: plain-text and Markdown tables; needed by pandas' `to_markdown`
- Package: `tabulate` (import `tabulate`)
- Docs: https://github.com/astanin/python-tabulate
- Popular extras: none in common use
