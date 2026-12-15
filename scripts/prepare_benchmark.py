#!/usr/bin/env python3
r"""Build offline LibriSpeech benchmark WAV files and reference transcripts.

Run from the repository root with Python 3.10+ and the flac executable.

    python3 scripts/prepare_benchmark.py --test-clean test-clean.tar.gz \
        --dev-other dev-other.tar.gz --output /tmp/parakeet-data

Each input can also be the unpacked split directory, e.g. LibriSpeech/test-clean.
Keep the speaker and chapter directories. The script accepts FLAC files or
uncompressed 16 kHz mono PCM16 WAV files in those directories.
The script reads only the clips listed in tests/fixtures/benchmark.txt.
It replaces matching WAV and TXT files in the output directory.
Reserve the eval_* cases for the final comparison after tuning.
"""

import argparse
import io
import math
import random
import subprocess
import sys
import tarfile
import wave
from array import array
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "tests/fixtures/benchmark.txt"
RATE = 16_000


def cases():
    """Read the manifest and keep evaluation speakers out of the tuning set."""
    groups = {}
    splits = {"test-clean": set(), "dev-other": set()}
    speakers = set()
    reserved = set()
    for row in MANIFEST.read_text().splitlines():
        if not row or row.startswith("#"):
            continue
        name, split, *ids = row.split()
        if name in groups or not ids:
            raise ValueError(f"duplicate or empty group {name}")
        groups[name] = ids
        for clip in ids:
            if any(clip in seen for seen in splits.values()):
                raise ValueError(f"repeated utterance {clip}")
            splits[split].add(clip)
            target = reserved if name.startswith("eval_") else speakers
            target.add(clip.split("-")[0])
    if speakers & reserved:
        raise ValueError(
            f"evaluation speakers reused for tuning: {speakers & reserved}"
        )
    for group in ("clean0", "other0"):
        for i, clip in enumerate(groups[group][:8]):
            groups[f"{group}_{i}"] = [clip]
    return groups, splits


def files(source: Path, ids: set[str]):
    """Read the selected chapters without extracting an archive to disk."""
    names = {f"{clip}.flac" for clip in ids}
    names.update(clip.rsplit("-", 1)[0] + ".trans.txt" for clip in ids)
    if source.is_dir():
        for name in sorted(names):
            speaker, chapter = name.split(".")[0].split("-")[:2]
            path = source / speaker / chapter / name
            if path.suffix == ".flac" and not path.exists():
                path = path.with_suffix(".wav")
            yield path.name, path.read_bytes()
        return
    with tarfile.open(source, "r|*") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if entry.isfile() and name in names:
                yield name, archive.extractfile(entry).read()
                names.remove(name)
                if not names:
                    break


def samples(name: str, data: bytes) -> bytes:
    if name.endswith(".flac"):
        data = subprocess.run(
            ["flac", "--silent", "--decode", "--stdout", "-"],
            input=data,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
    with wave.open(io.BytesIO(data)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"{name} must be mono 16-bit PCM at {RATE} Hz")
        pcm = wav.readframes(wav.getnframes())
        if not pcm or len(pcm) != 2 * wav.getnframes():
            raise ValueError(f"empty or incomplete audio in {name}")
        return pcm


def recordings(source: Path, ids: set[str]):
    audio = {}
    refs = {}
    for name, data in files(source, ids):
        if name.endswith(".trans.txt"):
            for row in data.decode().splitlines():
                clip, text = row.split(maxsplit=1)
                if clip in ids:
                    refs[clip] = text
        else:
            audio[Path(name).stem] = samples(name, data)
    missing = ids - (audio.keys() & refs.keys())
    if missing:
        raise ValueError(f"missing audio or transcript in {source}: {sorted(missing)}")
    return {clip: (audio[clip], refs[clip]) for clip in ids}


def transform(name: str, pcm: bytes) -> bytes:
    """Attenuate one passage by 24.08 dB and add white noise to another."""
    if name not in ("eval_quiet", "eval_noise"):
        return pcm
    signal = array("h", pcm)
    if sys.byteorder != "little":
        signal.byteswap()
    if name == "eval_quiet":
        for i, sample in enumerate(signal):
            signal[i] = round(sample / 16)
    else:
        # Uniform noise in [-a, a] has mean square a²/3. Target 15 dB SNR
        # over the entire passage, including its natural pauses.
        power = sum(x * x for x in signal) / len(signal)
        amplitude = math.sqrt(3 * power / 10**1.5)
        rng = random.Random(42)
        for i, sample in enumerate(signal):
            noisy = sample + round(amplitude * (2 * rng.random() - 1))
            signal[i] = min(32767, max(-32768, noisy))
    if sys.byteorder != "little":
        signal.byteswap()
    return signal.tobytes()


def write(output: Path, name: str, pcm: bytes, text: str):
    with wave.open(str(output / f"{name}.wav"), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    (output / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"{name:18} {len(pcm) / (2 * RATE):7.2f} s  {len(text.split()):4} words")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--test-clean", type=Path, required=True)
    parser.add_argument("--dev-other", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups, splits = cases()
    clips = recordings(args.test_clean, splits["test-clean"])
    clips.update(recordings(args.dev_other, splits["dev-other"]))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, ids in groups.items():
        pcm = b"".join(clips[clip][0] for clip in ids)
        text = " ".join(clips[clip][1] for clip in ids)
        write(args.output, name, transform(name, pcm), text)
    write(args.output, "eval_silence", bytes(35 * RATE * 2), "")


if __name__ == "__main__":
    main()
