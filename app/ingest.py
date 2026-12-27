"""PDF -> cleaned, section-aware, de-duplicated chunks with citation metadata."""
import re
from pathlib import Path
import pymupdf

DATA = Path(__file__).resolve().parent.parent / "data"
CATEGORY = {1: "Fixed Deposits & Wealth", 2: "Payments & UPI", 3: "Credit Cards",
            4: "Savings & Banking", 5: "Personal Loans", 6: "KYC & Security"}
HEADING = re.compile(r"^Section ([\w-]+): (.+)")
FAQ = re.compile(r"^Q\d{3}:")
BOILER = re.compile(r"^• (Instrument Category|Risk-o-meter|Tax implication|Verification|Switch Route|"
                    r"Reconciliation|Dispute turnaround|Account Classification|Statement proof|"
                    r"Support resolution|Security Event|Escalation|Regulatory reporting|Tier Scope|"
                    r"Billing Engine|Customer notification|Dispute window|Applicability|Exception criteria)")

def clean(s):
    s = re.sub(r"(?<![A-Za-z])I(?=\d)", "₹", s)   # the PDFs' rupee glyph extracts as "I"
    s = s.replace("■", "₹").replace("**", "").replace("`", "")
    return re.sub(r"[ \t]+", " ", s).strip()

def page_lines(page):
    """Text lines in reading order; ruled tables become 'Header: value' rows."""
    tables = page.find_tables().tables
    items = []
    for t in tables:
        rows = [[clean((c or "").replace("\n", " ")) for c in r] for r in t.extract()]
        for i, r in enumerate(rows[1:], 1):
            row = " | ".join(f"{h}: {v}" for h, v in zip(rows[0], r) if v)
            items.append((t.bbox[1] + i * 0.01, "[Table] " + row))
    for b in page.get_text("dict", sort=True)["blocks"]:
        for ln in b.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            mid = ((x0 + x1) / 2, (y0 + y1) / 2)
            if any(pymupdf.Rect(t.bbox).contains(mid) for t in tables):
                continue
            items.append((y0, clean("".join(s["text"] for s in ln["spans"]))))
    return [s for _, s in sorted(items, key=lambda i: i[0]) if s]

def split(lines, size=900, overlap=1):
    out, cur = [], []
    for ln in lines:
        if cur and sum(map(len, cur)) + len(ln) > size:
            out.append(cur)
            cur = cur[-overlap:]
        cur.append(ln)
    return out + [cur] if cur else out

def load_chunks(size=900):
    chunks, seen = [], set()
    for n, category in CATEGORY.items():
        source = f"sample_{n}.pdf"
        blocks, cur = [], None
        with pymupdf.open(DATA / source) as doc:
            for pno, page in enumerate(doc, 1):
                for ln in page_lines(page):
                    h = HEADING.match(ln)
                    if h:
                        cur = {"section": f"Section {h[1]}: {h[2]}", "page": pno, "lines": []}
                        blocks.append(cur)
                    elif FAQ.match(ln):
                        cur = {"section": "FAQ " + ln[:4], "page": pno, "lines": [ln]}
                        blocks.append(cur)
                    elif cur and not (cur["section"].startswith("FAQ") and BOILER.match(ln)):
                        cur["lines"].append(ln)
        for b in blocks:
            if not b["lines"]:
                continue
            is_faq = b["section"].startswith("FAQ")
            for part in ([b["lines"]] if is_faq else split(b["lines"], size)):
                body = " ".join(part)
                if is_faq:
                    key = re.sub(r"^Q\d+:|\([^()]*(case|query|inquiry) \d+\)|\[Reference[^\]]*\]", "", body)
                elif "Standards" in b["section"]:   # templated filler differing only in numbering
                    key = re.sub(r"\d+", "", body)
                else:
                    key = body
                key = source + re.sub(r"\W", "", key).lower()
                if key in seen:
                    continue
                seen.add(key)
                title = b["section"]
                chunks.append({"id": f"{n}-{len(chunks)}", "source": source, "category": category,
                               "section": title, "page": b["page"],
                               "text": body if is_faq else title + "\n" + "\n".join(part)})
    return chunks
