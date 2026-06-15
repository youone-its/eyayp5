"""
RAG Extraction Pipeline
Output: extracted/{doc_name}/text.txt, tables/*.csv, images/*.png, images_metadata.json, tables_metadata.json
"""

import os, json, csv, zipfile
from pathlib import Path
import fitz  # PyMuPDF
import pdfplumber
from docx import Document

try:
    import cv2
    import numpy as np
    import pytesseract
    from PIL import Image as PILImage
    # Check tesseract binary
    import subprocess
    subprocess.run(["tesseract", "--version"], capture_output=True, check=True)
    HAS_OCR_TABLE = True
except (ImportError, FileNotFoundError, subprocess.CalledProcessError):
    HAS_OCR_TABLE = False
    print("[WARN] cv2/numpy/pytesseract/PIL/tesseract tidak lengkap — OCR tabel gambar nonaktif")

UPLOADS = Path("./database-modul5-ai")
OUTPUT_BASE = Path("./extracted")

DOCS = {
    "Kurikulum":           UPLOADS / "Kurikulum.pdf",
    "Data_Dosen":          UPLOADS / "Data Dosen.pdf",
    "Jadwal_Perkuliahan_1":  UPLOADS / "Jadwal Perkuliahan.docx",
    "Jadwal_Perkuliahan_2":  UPLOADS / "Jadwal Perkuliahan.pdf",
    "Kalender-Akademik-ITS-Thn-Akademik-2025-2026":  UPLOADS / "Kalender-Akademik-ITS-Thn-Akademik-2025-2026.pdf",
    "Nilai_snbt_2025":  UPLOADS / "Nilai snbt 2025.pdf",
    "Peraturan_Akademik":  UPLOADS / "Peraturan Akademik.pdf",
    "Visi_Misi_Departemen":  UPLOADS / "Visi Misi Departemen.pdf",
    "Sosialisasi_Magang_dan_Prestasi_DTI":  UPLOADS / "Sosialisasi Magang dan Prestasi DTI.pdf",
}

# ───────────────────────── helpers ─────────────────────────

def make_dirs(name):
    base = OUTPUT_BASE / name
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "tables").mkdir(parents=True, exist_ok=True)
    return base

def save_txt(base, text):
    p = base / "text.txt"
    p.write_text(text, encoding="utf-8")
    print(f"  [TXT] {len(text):,} chars")

def save_csv(base, t_idx, page_num, table, ctx_before="", ctx_after=""):
    headers = [str(c or "") for c in table[0]]
    rows    = [[str(c or "") for c in row] for row in table[1:]]
    fname   = f"table_p{page_num:04d}_{t_idx}.csv"
    path    = base / "tables" / fname
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([headers] + rows)
    return {"file": fname, "page": page_num, "table_index_on_page": t_idx,
            "rows": len(rows), "columns": len(headers),
            "context_before": ctx_before[:200], "context_after": ctx_after[:200]}

def save_image(base, data, ext, page_num, i_idx, ctx_before="", ctx_after="", source=""):
    fname = f"img_p{page_num:04d}_{i_idx:02d}.{ext}"
    path  = base / "images" / fname
    path.write_bytes(data)
    return {"file": fname, "path": str(path), "page": page_num,
            "image_index_on_page": i_idx, "source": source,
            "context_before": ctx_before[:300], "context_after": ctx_after[:300]}

# ───────────────────────── OCR Table Image ─────────────────────────
# Khusus untuk gambar jadwal/tabel yang tidak punya text layer.
# Detect grid lines → crop tiap cell → OCR per cell → export CSV

_SCALE = 3
_MIN_CELL_AREA_FRAC = 1/2000
_MAX_CELL_AREA_FRAC = 1/3
_ROW_TOLERANCE = 15
_COL_TOLERANCE = 15

def _load_upscale(path):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    up = cv2.resize(img, (w*_SCALE, h*_SCALE), interpolation=cv2.INTER_CUBIC)
    return img, up, h, w

def _detect_cells(img_up):
    h, w = img_up.shape[:2]
    gray = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (w//10, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h//10))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)

    grid = cv2.bitwise_or(h_lines, v_lines)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grid = cv2.dilate(grid, kern, iterations=2)

    inv = cv2.bitwise_not(grid)
    num, _, stats, _ = cv2.connectedComponentsWithStats(inv)

    min_a = (w * h) * _MIN_CELL_AREA_FRAC
    max_a = (w * h) * _MAX_CELL_AREA_FRAC
    cells = []
    for i in range(1, num):
        x, y, cw, ch, area = [int(v) for v in stats[i]]
        if min_a < area < max_a and cw > 20 and ch > 10:
            cells.append((x, y, cw, ch))

    cells.sort(key=lambda c: (c[1], c[0]))
    return cells

def _ocr_cell(crop_bgr):
    try:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if np.mean(gray) < 128:
            gray = cv2.bitwise_not(gray)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        padded = cv2.copyMakeBorder(bw, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        txt = pytesseract.image_to_string(
            PILImage.fromarray(padded),
            lang="ind+eng",
            config="--psm 6 --oem 3",
        )
        txt = txt.strip().replace("\n", " ")
        if txt and sum(c.isalnum() for c in txt) < 2:
            txt = ""
        return txt
    except Exception:
        return ""

def _cells_to_grid(cell_data, scale):
    orig = [{"x": c["x"] // scale, "y": c["y"] // scale,
             "w": c["w"] // scale, "h": c["h"] // scale,
             "text": c["text"]} for c in cell_data]

    def group_by(items, key_fn, tol):
        groups = []
        for item in sorted(items, key=key_fn):
            k = key_fn(item)
            placed = False
            for g in groups:
                if abs(k - key_fn(g[0])) <= tol:
                    g.append(item)
                    placed = True
                    break
            if not placed:
                groups.append([item])
        return groups

    row_groups = group_by(orig, lambda c: c["y"], _ROW_TOLERANCE)
    for rg in row_groups:
        rg.sort(key=lambda c: c["x"])
    row_groups.sort(key=lambda rg: rg[0]["y"])
    grid = [[c["text"] for c in rg] for rg in row_groups]
    return grid, orig

def ocr_image_table(img_path, base):
    img_orig, img_up, h0, w0 = _load_upscale(img_path)
    cells = _detect_cells(img_up)
    if len(cells) < 4:
        return None

    cell_data = []
    for x, y, cw, ch in cells:
        crop = img_up[y:y+ch, x:x+cw]
        txt = _ocr_cell(crop)
        cell_data.append({"x": x, "y": y, "w": cw, "h": ch, "text": txt})

    grid, _ = _cells_to_grid(cell_data, _SCALE)
    grid = [row for row in grid if any(c.strip() for c in row)]

    if len(grid) < 2:
        return None

    stem = img_path.stem
    csv_name = f"{stem}_ocr.csv"
    csv_path = base / "tables" / csv_name
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in grid:
            writer.writerow(row)

    ocr_text = "\n".join(" | ".join(cell for cell in row) for row in grid)
    print(f"    [OCR Table] {img_path.name} → {csv_name} ({len(grid)} rows, {max(len(r) for r in grid)} cols)")
    return csv_path, grid, ocr_text

# ───────────────────────── PDF ─────────────────────────

def extract_pdf(name, pdf_path):
    print(f"\n{'='*55}\nExtracting PDF: {name}\n{'='*55}")
    base = make_dirs(name)
    text_parts, img_meta, tbl_meta = [], [], []

    fitz_doc = fitz.open(str(pdf_path))
    total    = len(fitz_doc)
    print(f"  Pages: {total}")

    seen_xrefs = set()   # deduplicate images across pages

    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, (pp, fp) in enumerate(zip(pdf.pages, fitz_doc.pages()), 1):
            if pno % 100 == 0:
                print(f"  ... page {pno}/{total}")

            # Text
            pg_text = pp.extract_text() or ""
            text_parts.append(f"\n\n[PAGE {pno}]\n{pg_text}")

            # Tables
            for t_idx, tbl in enumerate(pp.extract_tables() or []):
                if tbl and len(tbl) >= 2:
                    meta = save_csv(base, t_idx, pno, tbl,
                                    pg_text[:200], pg_text[-200:])
                    tbl_meta.append(meta)

            # Images (skip tiny / duplicate xrefs)
            for i_idx, img in enumerate(fp.get_images(full=True)):
                xref = img[0]
                if xref in seen_xrefs:
                    continue
                try:
                    pix = fitz.Pixmap(fitz_doc, xref)
                    if pix.width < 50 or pix.height < 50:
                        continue
                    if pix.n - pix.alpha > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    meta = save_image(base, pix.tobytes("png"), "png",
                                      pno, i_idx,
                                      pg_text[:300], pg_text[-300:],
                                      source=f"pdf_page_{pno}_xref_{xref}")
                    img_meta.append(meta)
                    seen_xrefs.add(xref)
                except Exception as e:
                    print(f"  [WARN] xref {xref} p{pno}: {e}")

    fitz_doc.close()

    save_txt(base, "".join(text_parts))

    # OCR table images (post-processing)
    if HAS_OCR_TABLE:
        for meta in img_meta:
            img_path = Path(meta["path"])
            if not img_path.exists():
                continue
            result = ocr_image_table(img_path, base)
            if result is None:
                continue
            csv_path, grid, ocr_text = result
            meta["ocr_text"] = ocr_text
            tbl_meta.append({
                "file": csv_path.name,
                "page": meta["page"],
                "table_index_on_page": len(tbl_meta),
                "rows": len(grid),
                "columns": max(len(r) for r in grid) if grid else 0,
                "source_image": meta["file"],
                "method": "ocr_table_image",
            })

    (base / "images_metadata.json").write_text(
        json.dumps(img_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (base / "tables_metadata.json").write_text(
        json.dumps(tbl_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [IMG]  {len(img_meta)} images")
    print(f"  [CSV]  {len(tbl_meta)} tables")
    print(f"  ✓ Done: {name}")
    return base

# ───────────────────────── DOCX ─────────────────────────

def extract_docx(name, docx_path):
    print(f"\n{'='*55}\nExtracting DOCX: {name}\n{'='*55}")
    base = make_dirs(name)
    img_meta = []

    # Text via python-docx
    doc   = Document(str(docx_path))
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(lines) if lines else \
        "[Document content is primarily images. See images/ folder.]"
    save_txt(base, full_text)

    # Images from zip
    with zipfile.ZipFile(str(docx_path)) as z:
        media = [n for n in z.namelist()
                 if n.startswith("word/media/") and
                 Path(n).suffix.lower() in {".png",".jpg",".jpeg",".gif",".bmp",".webp"}]
        print(f"  Found {len(media)} media files")

        doc_xml = z.read("word/document.xml").decode("utf-8", errors="replace")

        for i_idx, mname in enumerate(sorted(media)):
            ext  = Path(mname).suffix.lstrip(".")
            data = z.read(mname)
            fname_base = Path(mname).name

            # Try to find context around this image reference in XML
            idx = doc_xml.find(fname_base)
            ctx_before = doc_xml[max(0,idx-200):idx] if idx != -1 else ""
            ctx_after  = doc_xml[idx:idx+200]         if idx != -1 else ""

            meta = save_image(base, data, ext,
                              page_num=i_idx+1, i_idx=i_idx,
                              ctx_before=f"docx media: {fname_base} | " + ctx_before,
                              ctx_after=ctx_after,
                              source=f"docx_media_{fname_base}")
            img_meta.append(meta)

    # OCR table images (post-processing)
    tbl_meta = []
    if HAS_OCR_TABLE:
        for meta in img_meta:
            img_path = Path(meta["path"])
            if not img_path.exists():
                continue
            result = ocr_image_table(img_path, base)
            if result is None:
                continue
            csv_path, grid, ocr_text = result
            meta["ocr_text"] = ocr_text
            tbl_meta.append({
                "file": csv_path.name,
                "page": meta["page"],
                "table_index_on_page": len(tbl_meta),
                "rows": len(grid),
                "columns": max(len(r) for r in grid) if grid else 0,
                "source_image": meta["file"],
                "method": "ocr_table_image",
            })

    (base / "images_metadata.json").write_text(
        json.dumps(img_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (base / "tables_metadata.json").write_text(
        json.dumps(tbl_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [IMG]  {len(img_meta)} images")
    if tbl_meta:
        print(f"  [CSV]  {len(tbl_meta)} tables (OCR)")
    print(f"  ✓ Done: {name}")
    return base

# ───────────────────────── manifest ─────────────────────────

def write_manifest(results):
    manifest = {"description": "RAG Extraction Pipeline Output", "documents": []}
    for name, base in results.items():
        manifest["documents"].append({
            "name": name, "base_path": str(base),
            "files": {
                "text":             str(base/"text.txt"),
                "images_metadata":  str(base/"images_metadata.json"),
                "tables_metadata":  str(base/"tables_metadata.json"),
                "images_folder":    str(base/"images"),
                "tables_folder":    str(base/"tables"),
            },
            "stats": {
                "images": len(list((base/"images").glob("*"))),
                "tables": len(list((base/"tables").glob("*.csv"))),
            }
        })
    p = OUTPUT_BASE / "manifest.json"
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[MANIFEST] → {p}")

# ───────────────────────── main ─────────────────────────

if __name__ == "__main__":
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, path in DOCS.items():
        if not path.exists():
            print(f"[SKIP] {path} not found"); continue
        suf = path.suffix.lower()
        if   suf == ".pdf":           results[name] = extract_pdf(name, path)
        elif suf in (".docx",".doc"): results[name] = extract_docx(name, path)
        else: print(f"[SKIP] unknown format: {suf}")

    write_manifest(results)
    print("\n✅ All extractions complete!")