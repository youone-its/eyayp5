import os
import json
import argparse
import time
import base64
from pathlib import Path

from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_ROOT  = Path("./extracted/Jadwal_Perkuliahan_2/")
OUTPUT_ROOT = Path("./extracted/Jadwal_Perkuliahan_2/tables")

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

OPENCODE_BASE_URL = "https://opencode.ai/zen/v1"
OPENCODE_MODEL    = "deepseek-v4-flash"
RETRY_LIMIT       = 3
RETRY_DELAY       = 5   # detik

EXTRACTION_PROMPT = """
Kamu adalah ekstraktor data jadwal kuliah. Analisis gambar tabel jadwal ini dengan sangat teliti.

Ekstrak SETIAP mata kuliah yang ada menjadi JSON dengan struktur berikut:
{
  "source_file": "<nama file gambar>",
  "jadwal": [
    {
      "hari": "SENIN",
      "sesi_mulai": "08.20",
      "sesi_selesai": "10.00",
      "ruangan": "TW2-703",
      "kapasitas_bangku": 56,
      "matakuliah": "Integrasi Sistem C",
      "sks": 3,
      "semester": 4,
      "dosen": ["RR", "GS"],
      "tipe": "kuliah",
      "catatan": ""
    }
  ]
}

Aturan ekstraksi:
1. SATU entry per kombinasi unik (hari + sesi + ruangan + matakuliah)
2. Merged cells (sel yang mencakup beberapa baris waktu):
   - sesi_mulai = jam baris pertama yang dicakup
   - sesi_selesai = jam akhir baris terakhir yang dicakup
3. Ruangan: tulis persis sesuai header kolom, misal:
   "TW2-702", "TW2-703", "TW2-704", "TW2-705", "Lab 902", "SKPB (Tower 1)"
4. Kapasitas: angka dari label "[48 bangku]", null jika tidak ada
5. Dosen: array string. "RR, GS" → ["RR", "GS"]. Kosong → []
6. SKS: integer dari "(3 SKS)". null jika tidak tertulis
7. Semester: integer dari "Semester 4". null jika tidak tertulis
8. Tipe:
   - "kuliah"     → kelas reguler
   - "mengulang"  → jika ada label MENGULANG
   - "praktikum"  → jika di lab / ada label praktikum
9. Catatan: info tambahan misal jam khusus mengulang "07.00-08.40"
10. Jangan lewati sel — hanya sel kosong yang tidak dimasukkan
11. Format waktu: "HH.MM" (pakai titik, bukan titik dua)

Output HANYA JSON valid. Tanpa markdown, tanpa penjelasan, tanpa komentar.
"""

# ── Client ────────────────────────────────────────────────────────────────────

def get_client() -> OpenAI:
    api_key = os.environ.get("OPENCODE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENCODE_API_KEY tidak ditemukan.\n"
            "Set dulu: export OPENCODE_API_KEY='hehe rahasia'"
        )
    return OpenAI(
        api_key=api_key,
        base_url=OPENCODE_BASE_URL,
    )


def img_to_base64(img_path: Path) -> tuple[str, str]:
    """Return (base64_string, mime_type)."""
    ext_to_mime = {
        ".png":  "image/png",
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif":  "image/gif",
        ".bmp":  "image/bmp",
    }
    mime = ext_to_mime.get(img_path.suffix.lower(), "image/png")
    b64  = base64.standard_b64encode(img_path.read_bytes()).decode("utf-8")
    return b64, mime


def parse_raw_json(raw: str) -> dict:
    """Strip markdown fences lalu parse JSON."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # buang baris pertama (```json atau ```) dan terakhir (```)
        inner = lines[1:] if lines[0].startswith("```") else lines
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        text = "\n".join(inner).strip()
    return json.loads(text)


# ── Extractor ─────────────────────────────────────────────────────────────────

def extract_from_image(client: OpenAI, img_path: Path) -> dict:
    """Kirim gambar ke OpenCode vision API, terima JSON jadwal terstruktur."""
    b64, mime = img_to_base64(img_path)

    prompt = EXTRACTION_PROMPT.replace(
        '"<nama file gambar>"', f'"{img_path.name}"'
    )

    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = client.chat.completions.create(
                model=OPENCODE_MODEL,
                max_tokens=8192,
                temperature=0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime};base64,{b64}",
                                    "detail": "high",
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt,
                            },
                        ],
                    }
                ],
            )

            raw = response.choices[0].message.content or ""
            result = parse_raw_json(raw)

            # Pastikan ada key "jadwal"
            if "jadwal" not in result:
                result = {"source_file": img_path.name, "jadwal": result}

            result["source_file"] = img_path.name  # selalu akurat
            return result

        except json.JSONDecodeError as e:
            print(f"    [WARN] JSON parse error (attempt {attempt}/{RETRY_LIMIT}): {e}")
            if attempt == RETRY_LIMIT:
                return {
                    "source_file": img_path.name,
                    "error": "json_parse_failed",
                    "raw_response": raw,
                    "jadwal": [],
                }
            time.sleep(RETRY_DELAY)

        except Exception as e:
            print(f"    [WARN] API error (attempt {attempt}/{RETRY_LIMIT}): {e}")
            if attempt == RETRY_LIMIT:
                return {
                    "source_file": img_path.name,
                    "error": str(e),
                    "jadwal": [],
                }
            time.sleep(RETRY_DELAY * attempt)

    return {"source_file": img_path.name, "jadwal": [], "error": "max_retries_exceeded"}


# ── File Discovery ────────────────────────────────────────────────────────────

def find_images(input_root: Path) -> dict[str, list[Path]]:
    """
    Dua mode:
    - Jika input_root langsung berisi gambar → treat sebagai satu "group" tanpa subfolder
    - Jika input_root berisi subfolder → scan tiap subfolder
    """
    # Cek apakah ada gambar langsung di root
    direct = sorted([
        f for f in input_root.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    ])
    if direct:
        return {"." : direct}

    # Scan subfolder
    folders: dict[str, list[Path]] = {}
    for entry in sorted(input_root.iterdir()):
        if not entry.is_dir():
            continue
        images = sorted([
            f for f in entry.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        ])
        if images:
            folders[entry.name] = images
        else:
            print(f"  [SKIP] {entry.name}/ — tidak ada gambar")
    return folders


# ── Main ──────────────────────────────────────────────────────────────────────

def run(input_root: Path, output_root: Path):
    print(f"\n{'='*60}")
    print(f"  Schedule Extractor — OpenCode Vision")
    print(f"  Input : {input_root.resolve()}")
    print(f"  Output: {output_root.resolve()}")
    print(f"  Model : {OPENCODE_MODEL}")
    print(f"{'='*60}\n")

    if not input_root.exists():
        raise FileNotFoundError(f"Input folder tidak ditemukan: {input_root}")

    client  = get_client()
    folders = find_images(input_root)

    if not folders:
        print("[WARN] Tidak ada gambar ditemukan.")
        return

    total_files = sum(len(v) for v in folders.values())
    total_done = total_ok = total_err = 0

    for folder_name, images in folders.items():
        # Kalau "." berarti gambar ada langsung di root, output langsung ke output_root
        out_folder = output_root if folder_name == "." else output_root / folder_name
        out_folder.mkdir(parents=True, exist_ok=True)

        label = input_root.name if folder_name == "." else folder_name
        print(f"\n📁 {label}/  ({len(images)} gambar)")
        print(f"   Output → {out_folder}")

        for img_path in images:
            out_path = out_folder / f"{img_path.stem}.json"

            if out_path.exists():
                print(f"  [SKIP] {img_path.name} (sudah ada)")
                total_done += 1; total_ok += 1
                continue

            print(f"  → {img_path.name} ... ", end="", flush=True)
            result    = extract_from_image(client, img_path)
            n_jadwal  = len(result.get("jadwal", []))
            has_error = "error" in result

            out_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if has_error:
                print(f"❌ ERROR: {result['error']}")
                total_err += 1
            else:
                print(f"✓  {n_jadwal} entri")
                total_ok += 1

            total_done += 1
            if total_done < total_files:
                time.sleep(1)

    print(f"\n{'='*60}")
    print(f"  ✅ Selesai: {total_ok}/{total_done} berhasil", end="")
    if total_err:
        print(f", {total_err} error", end="")
    print(f"\n  Output → {output_root.resolve()}")
    print(f"{'='*60}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ekstraksi jadwal kuliah dari gambar via OpenCode Vision API"
    )
    parser.add_argument("--input",  "-i", type=Path, default=INPUT_ROOT,
                        help=f"Folder input (default: {INPUT_ROOT})")
    parser.add_argument("--output", "-o", type=Path, default=OUTPUT_ROOT,
                        help=f"Folder output JSON (default: {OUTPUT_ROOT})")
    parser.add_argument("--model",  "-m", type=str,  default=OPENCODE_MODEL,
                        help=f"Model ID (default: {OPENCODE_MODEL})")
    parser.add_argument("--base-url", type=str, default=OPENCODE_BASE_URL,
                        help=f"API base URL (default: {OPENCODE_BASE_URL})")

    args = parser.parse_args()
    OPENCODE_MODEL    = args.model
    OPENCODE_BASE_URL = args.base_url

    run(args.input, args.output)