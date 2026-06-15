import io, os, csv, re, json, zipfile, hashlib, tempfile, subprocess, shutil
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import cv2
from openai import OpenAI

OCR_LANG = ["en", "id"]

OLLAMA_CLIENT = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
OLLAMA_CLEANER_MODEL = "qwen2.5:7b"

_easyocr_reader = None
_image_hash_cache = {}

MIN_OCR_WIDTH = 300
MIN_OCR_HEIGHT = 200
MIN_OCR_BYTES = 20000

GARBAGE_KEYWORDS = [
    'tabun', 'i~elepon', 'peadaftaraa', 'peagumumaa', 'tiii`gc~i',
    'kamptls', 'dilcetahui', 'mcnimbang', 'mcngingat', 'keputusam',
    'kit~,?l~~', '?l~~ntfrian', 'peni)didikan', 'shins', 'ai~`',
    'tijknologi', 'h-hinting', 'x950806', '~~-ww', 'tertcmgga',
    'mcngubah', 'ditetapkaa', 'kctctapan', 'mcrupakan',
]


def _is_garbage_text(text, threshold=0.15):
    """Deteksi jika text layer hasil OCR berkualitas sampah.
    Hati-hati: tabel jadwal banyak angka/punctuation, jangan salah flag."""
    if not text or len(text.strip()) < 50:
        return False
    text_lower = text.lower()
    words = text.split()
    if not words:
        return True

    # 1. Deteksi karakter tidak wajar (tilde, backtick, caret, dll)
    #    Pipe | adalah artifact umum dari OCR tabel, bukan indikasi garbage.
    unusual_chars = sum(1 for c in text if c in '~`^_{}<>@#$%&*+=')
    unusual_ratio = unusual_chars / max(len(text), 1)

    # 2. Deteksi kata aneh — HANYA kata dengan >80% non-alpha
    #    (skip angka, tanggal, jam, kode ruang seperti TW2-705)
    weird_words = sum(1 for w in words if
        sum(1 for c in w if c.isalpha()) < len(w) * 0.2
        and sum(1 for c in w if c.isalpha()) > 0)
    weird_ratio = weird_words / max(len(words), 1)

    # 3. Deteksi keyword sampah spesifik
    garbage_hits = sum(1 for kw in GARBAGE_KEYWORDS if kw in text_lower)
    garbage_ratio = garbage_hits / max(len(words), 1)

    score = unusual_ratio * 30 + weird_ratio * 0.5 + garbage_ratio * 4
    return score > threshold


def _get_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(OCR_LANG, gpu=False)
    return _easyocr_reader


def _preprocess_for_ocr(pil_img, source_name=""):
    img = pil_img.convert("RGB")

    # Upscale lebih besar untuk dokumen tabel
    src_lower = source_name.lower()
    if any(kw in src_lower for kw in ['jadwal', 'kalender', 'nilai']):
        scale = 3
    else:
        scale = 2
    img = img.resize((img.width * scale, img.height * scale), Image.Resampling.LANCZOS)

    open_cv_image = np.array(img)
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 2
    )

    # Otsu binarization tambahan untuk tabel
    if any(kw in src_lower for kw in ['jadwal', 'nilai', 'kalender']):
        _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.bitwise_and(thresh, otsu)
        thresh = cv2.fastNlMeansDenoising(thresh, h=30)

    img = Image.fromarray(thresh).convert("RGB")
    return img


def _tesseract_ocr(pil_img, source_name=""):
    """Pytesseract dengan multiple PSM fallback."""
    try:
        import pytesseract
        # Skip jika tesseract binary tidak terinstall
        import shutil
        if shutil.which('tesseract') is None:
            return ""
        open_cv_image = np.array(pil_img.convert("RGB"))
        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Coba multiple PSM modes
        psms = [6, 3, 4, 11]
        for psm in psms:
            config = f'--oem 3 --psm {psm} -l ind+eng'
            text = pytesseract.image_to_string(thresh, config=config)
            if text.strip() and len(text.strip()) > 10 and not _is_garbage_text(text):
                return _clean(text.strip())
    except Exception:
        pass
    return ""


def _easyocr_ocr(pil_img, source_name=""):
    """EasyOCR dengan fallback preprocessing.
    Coba: (1) original upscaled → (2) grayscale → (3) adaptive threshold."""
    if pil_img.width < MIN_OCR_WIDTH or pil_img.height < MIN_OCR_HEIGHT:
        return ""

    reader = _get_reader()
    src_lower = source_name.lower()
    is_table = any(kw in src_lower for kw in ['jadwal', 'nilai', 'kalender'])
    scale = 3 if is_table else 2

    # Resize
    w, h = pil_img.size
    resized = pil_img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)

    # Strategy 1: try original (RGB, just resized)
    img_np = np.array(resized)
    raw_text = ""
    try:
        results = reader.readtext(img_np)
        if results and any(conf > 0.2 for _, _, conf in results):
            texts = [t for _, t, c in results if c > 0.2]
            raw_text = "\n".join(texts).strip()
    except Exception:
        pass

    # Strategy 2: try grayscale if original fails
    if not raw_text or len(raw_text) < 10:
        try:
            gray_np = np.array(resized.convert("L"))
            results = reader.readtext(gray_np)
            if results and any(conf > 0.2 for _, _, conf in results):
                texts = [t for _, t, c in results if c > 0.2]
                raw_text = "\n".join(texts).strip()
        except Exception:
            pass

    # Strategy 3: try preprocessed (adaptive threshold) as last resort
    if not raw_text or len(raw_text) < 10:
        try:
            processed = _preprocess_for_ocr(pil_img, source_name)
            proc_np = np.array(processed)
            results = reader.readtext(proc_np)
            if results and any(conf > 0.2 for _, _, conf in results):
                texts = [t for _, t, c in results if c > 0.2]
                raw_text = "\n".join(texts).strip()
        except Exception:
            pass

    if not raw_text or len(raw_text) < 3:
        return ""
    return raw_text


def _ocr(pil_img, source_name=""):
    """Unified OCR: EasyOCR raw text (no LLM cleaner — causes prompt leakage)."""
    raw_text = _easyocr_ocr(pil_img, source_name)

    # Fallback ke Tesseract jika EasyOCR gagal
    if not raw_text or _is_garbage_text(raw_text):
        fallback = _tesseract_ocr(pil_img, source_name)
        if fallback:
            print(f"      [Fallback] EasyOCR empty/garbage → Tesseract OK")
        return fallback

    return raw_text


def _clean(text):
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def _image_hash(pil_img):
    img_bytes = io.BytesIO()
    pil_img.save(img_bytes, format='PNG')
    return hashlib.md5(img_bytes.getvalue()).hexdigest()


def _save_img(pil_img, out_dir, name):
    global _image_hash_cache
    d = Path(out_dir) / "images"
    d.mkdir(exist_ok=True)
    p = d / f"{name}.png"
    pil_img.save(p)
    img_hash = _image_hash(pil_img)
    _image_hash_cache[img_hash] = str(p)
    return str(p)


def _is_duplicate(pil_img):
    global _image_hash_cache
    img_hash = _image_hash(pil_img)
    return img_hash in _image_hash_cache


def _get_existing_path(pil_img):
    global _image_hash_cache
    img_hash = _image_hash(pil_img)
    return _image_hash_cache.get(img_hash)


def _extract_pdf(pdf_path, out_dir, force_ocr=False):
    import fitz
    name = Path(pdf_path).stem
    doc = fitz.open(pdf_path)

    # Per-page text quality check
    page_texts = []
    for page in doc:
        t = page.get_text("text").strip()
        page_texts.append(t)

    has_text = any(t for t in page_texts)
    text_is_garbage = has_text and all(
        not t or _is_garbage_text(t) for t in page_texts
    )

    # Force OCR if text layer is garbage or forced
    use_full_ocr = force_ocr or not has_text or text_is_garbage

    if text_is_garbage:
        print(f"  {doc.page_count} halaman | text layer GARBAGE → fallback OCR")

    elements = []
    dup_count = 0

    for i, page in enumerate(doc):
        n = i + 1

        if not use_full_ocr:
            # Use text layer (assumed clean)
            page_text = _clean(page_texts[i])
            if page_text:
                elements.append({
                    "type": "text",
                    "page": n,
                    "position": len(elements),
                    "content": page_text
                })
        else:
            # Full-page OCR — render at 1x, _easyocr_ocr will upscale
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_ocr = _clean(_ocr(img, name))
            if page_ocr:
                elements.append({
                    "type": "text",
                    "page": n,
                    "position": len(elements),
                    "content": page_ocr,
                    "method": "full_page_ocr"
                })

        # Extract embedded images
        for j, info in enumerate(page.get_images(full=True)):
            try:
                base = doc.extract_image(info[0])
                pil = Image.open(io.BytesIO(base["image"])).convert("RGB")
                img_bytes = len(base["image"])

                if _is_duplicate(pil):
                    dup_count += 1
                    continue

                if pil.width < MIN_OCR_WIDTH or pil.height < MIN_OCR_HEIGHT:
                    continue

                path = _save_img(pil, out_dir, f"{name}_p{n}_img{j+1}")
                ocr_text = ""
                if img_bytes > MIN_OCR_BYTES:
                    ocr_text = _clean(_ocr(pil, name))

                elements.append({
                    "type": "image",
                    "page": n,
                    "position": len(elements),
                    "image_path": path,
                    "image_index": j + 1,
                    "ocr_text": ocr_text,
                    "format": base["ext"],
                    "size_bytes": img_bytes,
                    "dimensions": f"{pil.width}x{pil.height}"
                })
            except Exception as e:
                elements.append({
                    "type": "image",
                    "page": n,
                    "position": len(elements),
                    "image_index": j + 1,
                    "error": str(e)
                })

        if n % 10 == 0 or n == doc.page_count:
            print(f"  halaman {n}/{doc.page_count}", end="\r")
    print()
    if dup_count > 0:
        print(f"  ✓ {dup_count} gambar duplikat dilewati")

    return {
        "file": str(pdf_path),
        "name": name,
        "type": "pdf",
        "method": "ocr" if use_full_ocr else "text_layer",
        "elements": elements
    }


def _extract_docx_tables(doc):
    tables_text = []
    for i, table in enumerate(doc.tables):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
        if rows:
            header = rows[0]
            separator = "|" + "|".join(["---"] * len(table.rows[0].cells)) + "|"
            table_md = "\n".join([header, separator] + rows[1:])
            tables_text.append(table_md)
    return "\n\n".join(tables_text)


def _convert_docx_to_pdf(docx_path):
    """Konversi DOCX ke PDF via LibreOffice untuk ekstraksi OCR."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                ['libreoffice', '--headless', '--convert-to', 'pdf',
                 str(docx_path), '--outdir', tmpdir],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0:
                pdf_name = Path(docx_path).stem + '.pdf'
                pdf_path = Path(tmpdir) / pdf_name
                if pdf_path.exists():
                    dest = Path(docx_path).parent / pdf_name
                    shutil.copy2(str(pdf_path), str(dest))
                    print(f"  ✓ Konversi berhasil: {dest}")
                    return str(dest)
            else:
                print(f"  ✗ LibreOffice gagal: {result.stderr[:200]}")
    except subprocess.TimeoutExpired:
        print(f"  ✗ LibreOffice timeout (120s)")
    except Exception as e:
        print(f"  ✗ LibreOffice error: {e}")
    return None


def _extract_docx(docx_path, out_dir):
    from docx import Document
    name = Path(docx_path).stem
    doc = Document(docx_path)

    paras = [p.text for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(paras)

    tables_text = _extract_docx_tables(doc)
    if tables_text:
        full_text = full_text + "\n\n" + tables_text if full_text else tables_text

    # Jika DOCX tidak punya teks bermakna, konversi ke PDF dulu untuk OCR
    total_text_len = len(full_text.strip())
    if total_text_len < 50:
        print(f"  Teks langsung hanya {total_text_len} chars. Konversi DOCX → PDF...")
        pdf_path = _convert_docx_to_pdf(docx_path)
        if pdf_path:
            print(f"  Ekstraksi dari PDF hasil konversi (force OCR)...")
            pdf_data = _extract_pdf(pdf_path, out_dir, force_ocr=True)
            pdf_data["file"] = str(docx_path)  # tetap pakai nama DOCX asli
            # Rename file hasil PDF ke nama DOCX asli jika berbeda
            orig_name = pdf_data["name"]
            if orig_name != name:
                pdf_data["name"] = name
                csv_src = Path(out_dir, f"{orig_name}.csv")
                csv_dst = Path(out_dir, f"{name}.csv")
                if csv_src.exists():
                    if csv_dst.exists():
                        os.remove(csv_dst)
                    os.rename(csv_src, csv_dst)
                json_src = Path(out_dir, f"{orig_name}.json")
                json_dst = Path(out_dir, f"{name}.json")
                if json_src.exists():
                    if json_dst.exists():
                        os.remove(json_dst)
                    os.rename(json_src, json_dst)
            return pdf_data

    elements = []
    dup_count = 0

    if full_text.strip():
        elements.append({
            "type": "text",
            "page": None,
            "position": 0,
            "content": _clean(full_text)
        })

    with zipfile.ZipFile(docx_path) as z:
        media = sorted([f for f in z.namelist() if f.startswith("word/media/")])
        for j, m in enumerate(media):
            try:
                pil = Image.open(io.BytesIO(z.read(m))).convert("RGB")

                if _is_duplicate(pil):
                    dup_count += 1
                    continue

                if pil.width < MIN_OCR_WIDTH or pil.height < MIN_OCR_HEIGHT:
                    continue

                path = _save_img(pil, out_dir, f"{name}_img{j+1}")
                ocr_text = _clean(_ocr(pil, name))
                elements.append({
                    "type": "image",
                    "page": None,
                    "position": len(elements),
                    "image_path": path,
                    "image_index": j + 1,
                    "source": m,
                    "size": f"{pil.width}x{pil.height}",
                    "ocr_text": ocr_text
                })
                print(f"  gambar {j+1}/{len(media)}", end="\r")
            except Exception as e:
                elements.append({
                    "type": "image",
                    "page": None,
                    "position": len(elements),
                    "image_index": j + 1,
                    "source": m,
                    "error": str(e)
                })
        if media:
            print()

    if dup_count > 0:
        print(f"  ✓ {dup_count} gambar duplikat dilewati")

    if not full_text.strip() and media:
        all_ocr = []
        for el in elements:
            if el["type"] == "image" and el.get("ocr_text"):
                all_ocr.append(el["ocr_text"])
        combined = "\n\n---\n\n".join(all_ocr)
        if combined.strip():
            elements.insert(0, {
                "type": "text",
                "page": None,
                "position": 0,
                "content": _clean(combined),
                "method": "combined_ocr"
            })
            for i, el in enumerate(elements):
                el["position"] = i

    return {
        "file": str(docx_path),
        "name": name,
        "type": "docx",
        "method": "text_direct" if full_text.strip() else "ocr_image_only",
        "elements": elements
    }


def _build_correlations(doc_data):
    elements = doc_data["elements"]
    text_elements = [e for e in elements if e["type"] == "text" and e.get("content")]
    image_elements = [e for e in elements if e["type"] == "image"]

    for img in image_elements:
        img_pos = img["position"]
        before_texts = []
        after_texts = []

        for txt in text_elements:
            txt_pos = txt["position"]
            if txt_pos < img_pos:
                before_texts.append((txt_pos, txt))
            elif txt_pos > img_pos:
                after_texts.append((txt_pos, txt))

        before_texts.sort(key=lambda x: x[0], reverse=True)
        after_texts.sort(key=lambda x: x[0])

        img["context_before"] = before_texts[0][1]["content"][:500] if before_texts else None
        img["context_after"] = after_texts[0][1]["content"][:500] if after_texts else None
        img["context_before_page"] = before_texts[0][1].get("page") if before_texts else None
        img["context_after_page"] = after_texts[0][1].get("page") if after_texts else None

    return doc_data


def _save_json(doc_data, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / f"{doc_data['name']}.json"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(doc_data, f, ensure_ascii=False, indent=2)
    return jpath


def _save_csv(doc_data, out_dir):
    stem = doc_data["name"]
    out = Path(out_dir)
    cpath = out / f"{stem}.csv"

    rows = []
    for el in doc_data["elements"]:
        if el["type"] == "text":
            rows.append({
                "source_file": stem,
                "type": "text",
                "page": el.get("page", ""),
                "position": el["position"],
                "image_index": "",
                "image_path": "",
                "content": el.get("content", ""),
                "context_before": "",
                "context_after": ""
            })
        elif el["type"] == "image":
            rows.append({
                "source_file": stem,
                "type": "image_ocr",
                "page": el.get("page", ""),
                "position": el["position"],
                "image_index": el.get("image_index", ""),
                "image_path": el.get("image_path", ""),
                "content": el.get("ocr_text", ""),
                "context_before": el.get("context_before", "") or "",
                "context_after": el.get("context_after", "") or ""
            })

    with open(cpath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source_file", "type", "page", "position", "image_index",
                        "image_path", "content", "context_before", "context_after"],
            quoting=csv.QUOTE_ALL,
            escapechar='\\',
            doublequote=True
        )
        writer.writeheader()
        writer.writerows(rows)

    return cpath


def extract_file(file_path, output_dir="hasil_ekstraksi"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ext = Path(file_path).suffix.lower()
    print(f"\n[{'PDF' if ext == '.pdf' else 'DOCX'}] {Path(file_path).name}")

    if ext == ".pdf":
        data = _extract_pdf(file_path, out)
    elif ext in (".docx", ".doc"):
        data = _extract_docx(file_path, out)
    else:
        raise ValueError(f"Format tidak didukung: {ext}")

    data = _build_correlations(data)
    jp = _save_json(data, out)
    cp = _save_csv(data, out)
    print(f"  ✓ JSON → {jp}")
    print(f"  ✓ CSV  → {cp}")
    return data


def extract_folder(folder_path, output_dir="hasil_ekstraksi"):
    folder = Path(folder_path)
    files = sorted(list(folder.glob("*.pdf")) + list(folder.glob("*.docx")))
    if not files:
        print(f"Tidak ada file PDF/DOCX di: {folder_path}")
        return []
    print(f"Ditemukan {len(files)} file:")
    for f in files:
        print(f"  - {f.name}")
    results = []
    for f in files:
        try:
            results.append(extract_file(str(f), output_dir))
        except Exception as e:
            print(f"  ✗ {f.name} GAGAL: {e}")
            import traceback
            traceback.print_exc()
    print(f"\nSelesai! Hasil di: {output_dir}/")
    return results


def query_by_keyword(folder_path, keyword):
    folder = Path(folder_path)
    json_files = sorted(folder.glob("*.json"))
    results = []

    keyword_lower = keyword.lower()

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            doc = json.load(f)

        for el in doc.get("elements", []):
            matched = False
            match_location = None

            if el["type"] == "text":
                if keyword_lower in el.get("content", "").lower():
                    matched = True
                    match_location = "text"
            elif el["type"] == "image":
                if keyword_lower in el.get("ocr_text", "").lower():
                    matched = True
                    match_location = "image_ocr"
                elif el.get("context_before") and keyword_lower in el["context_before"].lower():
                    matched = True
                    match_location = "context_before"
                elif el.get("context_after") and keyword_lower in el["context_after"].lower():
                    matched = True
                    match_location = "context_after"

            if matched:
                results.append({
                    "source": doc["name"],
                    "file": doc["file"],
                    "element_type": el["type"],
                    "match_location": match_location,
                    "page": el.get("page"),
                    "position": el["position"],
                    "content": el.get("content") or el.get("ocr_text", ""),
                    "image_path": el.get("image_path"),
                    "context_before": el.get("context_before"),
                    "context_after": el.get("context_after")
                })

    return results


def query_with_images(folder_path, keyword):
    matches = query_by_keyword(folder_path, keyword)
    image_results = []
    text_results = []

    for m in matches:
        if m["element_type"] == "image" and m.get("image_path"):
            image_results.append(m)
        elif m["element_type"] == "text":
            text_results.append(m)

    related_images = []
    for txt in text_results:
        for jf in Path(folder_path).glob("*.json"):
            with open(jf, "r", encoding="utf-8") as f:
                doc = json.load(f)
            if doc["name"] != txt["source"]:
                continue
            for el in doc.get("elements", []):
                if el["type"] == "image":
                    ctx_before = el.get("context_before", "") or ""
                    ctx_after = el.get("context_after", "") or ""
                    if keyword.lower() in ctx_before.lower() or keyword.lower() in ctx_after.lower():
                        related_images.append({
                            "source": doc["name"],
                            "image_path": el.get("image_path"),
                            "ocr_text": el.get("ocr_text", ""),
                            "page": el.get("page"),
                            "context_before": ctx_before[:200],
                            "context_after": ctx_after[:200],
                            "relation": "nearby_text_contains_keyword"
                        })

    return {
        "keyword": keyword,
        "text_matches": text_results,
        "direct_image_matches": image_results,
        "related_images": related_images
    }
