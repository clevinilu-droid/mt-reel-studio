"""Bước 4 (Export & Kiểm lỗi bắt buộc): Xuất lại vi/en/ja/ko.srt từ role_lines.json và chạy audit_step4.py --strict."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Export .srt from role_lines.json and run Step 4 strict QA.")
    ap.add_argument("role_lines", type=Path, help="Path to 03_buoc4_ban_dich_da_ngon_ngu/role_lines.json")
    ap.add_argument("--stem", default="", help="Optional output stem for 04_buoc5_thanh_pham_youtube/subtitles/<stem>.*")
    ap.add_argument("--compare-part", type=Path, default=None, help="Optional other part's role_lines.json for cross-part check")
    args = ap.parse_args()

    records = json.loads(args.role_lines.read_text(encoding="utf-8"))
    # Re-index cleanly 1..N
    for idx, r in enumerate(records, 1):
        r["id"] = idx
    args.role_lines.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    b4_dir = args.role_lines.parent
    langs = [lg for lg in ("vi", "en", "ja", "ko", "es") if records and lg in records[0]]
    for lang in langs:
        blocks = [f"{r['id']}\n{r['start']} --> {r['end']}\n{r[lang]}\n" for r in records]
        (b4_dir / f"{lang}.srt").write_text("\n".join(blocks), encoding="utf-8")

    if args.stem:
        sub_dir = b4_dir.parent / "04_buoc5_thanh_pham_youtube" / "subtitles"
        sub_dir.mkdir(parents=True, exist_ok=True)
        for lang in langs:
            src_srt = b4_dir / f"{lang}.srt"
            dst_srt = sub_dir / f"{args.stem}.{lang}.srt"
            dst_srt.write_text(src_srt.read_text(encoding="utf-8"), encoding="utf-8")

    audit_cmd = [sys.executable, str(Path(__file__).resolve().parent / "audit_step4.py"), str(args.role_lines), "--strict"]
    if args.compare_part:
        audit_cmd.extend(["--compare-part", str(args.compare_part)])
    return subprocess.run(audit_cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
