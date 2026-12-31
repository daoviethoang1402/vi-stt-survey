"""Build a dataset folder's `manifest.jsonl` from its mic transcript and audio.

The transcript is a list of `{"file": ..., "segments": [{"start", "end", "text"}, ...]}`.
Every sample is `data_class: vi` with `spoken_form: []` (no hotword labels: only WER is
meaningful). `ref` is the text of the segments joined in time order, then normalized with
`normalize()`. A file without segments gets `ref: ""`. Unreadable audio files (e.g.
0-byte recordings) are skipped and listed on stderr.

Layout of a dataset folder (e.g. `datatest/`), fixed names:

    <dataset-dir>/mic_transcript.json   read
    <dataset-dir>/samples/              read: the WAV files named in the transcript
    <dataset-dir>/manifest.jsonl        written (overwritten if present)

Other files in the folder are ignored. `audio` is always `samples/<clip>.wav`. A record has
no `id`: `audio` identifies the clip. Model outputs name a clip as
`<dataset folder name>/<audio>`, e.g. `datatest/samples/P003_C01.wav`: the folder's name
only, never the path typed on the command line. If the folder has no `hotwords.yaml`, an
empty one (`entries: []`) is created.

A relative `--dataset-dir` is relative to the directory the command is run from:

    python scripts/build_manifest.py --dataset-dir datatest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import unicodedata
import soundfile as sf

TRANSCRIPT, SAMPLES, MANIFEST = "mic_transcript.json", "samples", "manifest.jsonl"
EMPTY_HOTWORDS = "# No keyword labels in this dataset: only WER is meaningful.\nentries: []\n"

def normalize(text: str) -> str:
    """NFC → lowercase → every Unicode punctuation char becomes a space → collapse spaces.

    Applied to both the label and the output. Tone marks are kept (`hóa` ≠ `hoa`).
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def audio_info(path: Path) -> dict:
    info = sf.info(path)
    return {
        "duration_seconds": round(info.duration, 3),
        "sample_rate_hz": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype,
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build <dataset-dir>/manifest.jsonl (WER only) from <dataset-dir>/mic_transcript.json "
                    "and <dataset-dir>/samples/.")
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="dataset folder holding mic_transcript.json and samples/, e.g. datatest")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = args.dataset_dir.resolve()  # a relative path is relative to the current directory
    transcript, audio_dir, output = dataset / TRANSCRIPT, dataset / SAMPLES, dataset / MANIFEST
    if not dataset.is_dir():
        print(f"dataset folder not found: {dataset}", file=sys.stderr)
        return 1
    missing = [p for p, ok in ((transcript, transcript.is_file()), (audio_dir, audio_dir.is_dir())) if not ok]
    if missing:
        print(f"{dataset} must hold {TRANSCRIPT} and {SAMPLES}/; missing: "
              + ", ".join(p.name + ("/" if p == audio_dir else "") for p in missing), file=sys.stderr)
        return 1

    entries = json.loads(transcript.read_text(encoding="utf-8"))
    records, skipped = [], []
    for entry in entries:
        path = audio_dir / entry["file"]
        try:
            info = audio_info(path)
        except (sf.LibsndfileError, OSError) as error:
            skipped.append(f"{entry['file']}: {error}")
            continue
        segments = sorted(entry.get("segments") or [], key=lambda seg: seg["start"])
        records.append({
            "data_class": "vi",
            "audio": f"{SAMPLES}/{entry['file']}",
            "ref": normalize(" ".join(seg["text"] for seg in segments)),
            "spoken_form": [],
            "annotation_status": "reviewed",
            "keywords": [],
            "tags": ["mic"],
            "source": {"dataset": transcript.name, "file": entry["file"], "segments": len(segments)},
            "audio_info": info,
        })

    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    hotwords = dataset / "hotwords.yaml"
    if not hotwords.exists():
        hotwords.write_text(EMPTY_HOTWORDS, encoding="utf-8")
        print(f"created {hotwords} (entries: [])")
    empty = sum(1 for r in records if not r["ref"])
    print(f"{output}: {len(records)} samples ({empty} with empty ref), {len(skipped)} skipped")
    for line in skipped:
        print(f"  skipped {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
