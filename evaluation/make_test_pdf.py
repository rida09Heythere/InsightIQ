"""Build a small synthetic PDF with known facts on known pages (for RAG evaluation)."""
from pathlib import Path
from pypdf import PdfReader

PAGES = [
    [
        "Helio Freight - Company Overview",
        "",
        "Helio Freight was founded in 2014 in Lisbon, Portugal.",
        "The company employs 212 people across four offices.",
        "Its chief executive officer is Marta Quintero.",
        "Helio Freight provides cargo tracking software for logistics firms.",
    ],
    [
        "Helio Freight - Products",
        "",
        "Cargo Tracker Pro launched in March 2019 and costs 49 dollars per month.",
        "Route Optimizer launched in 2021 and plans delivery routes automatically.",
        "The Fleet Dashboard product shows live vehicle positions on a map.",
    ],
    [
        "Helio Freight - Financial Results",
        "",
        "Revenue for fiscal year 2023 was 18.4 million dollars.",
        "The net profit margin for fiscal year 2023 was 11.2 percent.",
        "Fuel is the largest cost, at 38 percent of total expenses.",
    ],
    [
        "Helio Freight - Company Policies",
        "",
        "Employees may work remotely up to 3 days per week.",
        "Customers have a 21 day refund window after purchase.",
        "Customer support is available from 8am to 6pm Central European Time.",
    ],
    [
        "Helio Freight - Sustainability",
        "",
        "Emissions have fallen 27 percent since 2020.",
        "The delivery fleet now includes 64 electric vans.",
        "The company targets net zero emissions by 2035.",
    ],
]


def esc(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages):
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(pages):
        content_num = 5 + 2 * i
        objs.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                "/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_num} 0 R >>"
            ).encode()
        )
        stream = "BT /F1 12 Tf 18 TL 72 738 Td\n"
        stream += "\n".join(f"({esc(line)}) '" for line in lines)
        stream += "\nET"
        data = stream.encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_start = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n"
    ).encode()
    return bytes(out)


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "fixtures" / "helio_freight.pdf"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(build_pdf(PAGES))

    reader = PdfReader(str(path))
    print(f"Wrote {path.name}: {len(reader.pages)} pages")
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        print(f"  page {number}: {text.splitlines()[0] if text else '(NO TEXT)'}")