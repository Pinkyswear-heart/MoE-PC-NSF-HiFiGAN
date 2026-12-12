"""
扫描歌声干声目录，统计采样率、声道数、位深、时长分布与潜在问题文件。
用法：
    python scripts/inspect_dataset.py --dir ../data/raw_wavs
"""

import argparse
import collections
import pathlib
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description="Inspect singing vocoder audio dataset")
    parser.add_argument("--dir", required=True, help="Directory containing .wav/.flac files")
    parser.add_argument("--target_sr", type=int, default=44100, help="Expected minimum sample rate")
    args = parser.parse_args()

    root = pathlib.Path(args.dir)
    if not root.exists():
        print(f"[ERROR] Directory does not exist: {root.resolve()}")
        return

    files = sorted(list(root.rglob("*.wav")) + list(root.rglob("*.flac")))
    if not files:
        print(f"[WARN] No .wav or .flac files found under {root.resolve()}")
        return

    sr_counter = collections.Counter()
    ch_counter = collections.Counter()
    sub_counter = collections.Counter()
    durs = []
    too_short = []
    low_sr = []
    errors = []

    for f in files:
        try:
            info = sf.info(str(f))
            sr_counter[info.samplerate] += 1
            ch_counter[info.channels] += 1
            sub_counter[info.subtype] += 1
            durs.append(info.duration)
            if info.duration < 1.0:
                too_short.append((f.name, info.duration))
            if info.samplerate < args.target_sr:
                low_sr.append((f.name, info.samplerate))
        except Exception as e:
            errors.append((f.name, str(e)))

    total_sec = sum(durs)
    print(f"=== Dataset Summary: {root.resolve()} ===")
    print(f"Total audio files : {len(files)} (readable: {len(durs)}, errors: {len(errors)})")
    print(f"Total duration    : {total_sec / 3600:.2f} hours ({total_sec / 60:.1f} min)")
    if durs:
        durs_sorted = sorted(durs)
        print(
            f"Duration (sec)    : min={durs_sorted[0]:.2f}, "
            f"median={durs_sorted[len(durs_sorted)//2]:.2f}, "
            f"mean={total_sec/len(durs):.2f}, max={durs_sorted[-1]:.2f}"
        )
    print(f"Sample rates      : {dict(sr_counter)}")
    print(f"Channels          : {dict(ch_counter)}")
    print(f"Subtypes          : {dict(sub_counter)}")
    if low_sr:
        print(f"[WARN] {len(low_sr)} files have sample rate < {args.target_sr} Hz (first 5): {low_sr[:5]}")
    if too_short:
        print(f"[WARN] {len(too_short)} files are shorter than 1.0s (first 5): {too_short[:5]}")
    if errors:
        print(f"[ERROR] Failed to read {len(errors)} files (first 5): {errors[:5]}")


if __name__ == "__main__":
    main()
