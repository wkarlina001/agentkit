import pymupdf

from agentkit.watch.fetch import extract_text


def test_extract_text_from_pdf_bytes():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Wake Turbulence Separation Study", fontsize=16)
    page.insert_text((72, 120), "Results on runway capacity follow.", fontsize=11)
    data = doc.tobytes()
    doc.close()
    title, text = extract_text(data, "application/pdf", "https://x/paper.pdf")
    assert "Wake Turbulence Separation Study" in title
    assert "runway capacity" in text


def test_extract_text_from_html_and_sniffs_pdf_without_content_type():
    html = b"""<html><head><title>Agent Harness Notes</title><style>p{}</style></head>
    <body><nav>menu menu</nav><article><h1>Agent Harness Notes</h1>
    <p>An agent harness is the loop around the model. It dispatches tool calls and keeps the transcript.</p>
    <p>Budgets stop runaway loops. Confirmation gates protect side effects.</p></article>
    <script>var x = 1;</script></body></html>"""
    title, text = extract_text(html, "text/html; charset=utf-8", "https://example.org/notes")
    assert title == "Agent Harness Notes"
    assert "dispatches tool calls" in text and "var x" not in text

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "sniffed pdf body", fontsize=12)
    data = doc.tobytes()
    doc.close()
    _, text = extract_text(data, "", "https://x/no-type")
    assert "sniffed pdf body" in text
