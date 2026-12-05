#!/usr/bin/env python3
import argparse
import math
import os


class LabelInfo:
    def __init__(self, start: str, end: str, label_id: str) -> None:
        self.label_id = label_id
        self.start = start
        self.end = end


class SegInfo:
    def __init__(self) -> None:
        self.segs = []
        self.start = -1
        self.end = -1

    def add(self, start: float | str, end: float | str, label: str) -> None:
        start = float(start)
        end = float(end)
        if self.start < 0 or self.start > start:
            self.start = start
        if self.end < end:
            self.end = end
        self.segs.append((start, end, label))

    def split(self, threshold: float = 10) -> list[list[tuple[float, float, str]]]:
        seg_num = math.ceil((self.end - self.start) / threshold)
        if seg_num == 1:
            return [self.segs]
        avg = (self.end - self.start) / seg_num
        return_seg = []

        start_time = self.start
        cache_seg = []
        for seg in self.segs:
            cache_time = seg[1] - start_time
            if cache_time > avg:
                return_seg.append(cache_seg)
                start_time = seg[0]
                cache_seg = [seg]
            else:
                cache_seg.append(seg)

        return_seg.append(cache_seg)
        return return_seg


def pack_zero(file_id: str, number: int | str, length: int = 4) -> str:
    number = str(number)
    return file_id + "_" + "0" * (length - len(number)) + number


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare segments from HTS-style alignment files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scp", type=str, help="scp folder")
    parser.add_argument(
        "threshold", type=int, help="threshold for silence identification."
    )
    parser.add_argument(
        "--silence", action="append", help="silence_phone", default=["pau"]
    )
    return parser


def make_segment(
    file_id: str,
    labels: list[LabelInfo],
    threshold: float = 13.5,
    sil: list[str] | None = None,
) -> dict[str, list[tuple[float, float, str]]]:
    if sil is None:
        sil = ["pau", "br", "sil"]
    segments = []
    segment = SegInfo()
    last_label = None
    for label in labels:
        if last_label is not None and last_label.end < label.start:
            if len(segment.segs) > 0:
                segments.extend(segment.split(threshold=threshold))
                segment = SegInfo()
            continue
        segment.add(label.start, label.end, label.label_id)

    if len(segment.segs) > 0:
        segments.extend(segment.split(threshold=threshold))

    segments_w_id = {}
    id = 0
    for seg in segments:
        if len(seg) == 0:
            continue
        segments_w_id[pack_zero(file_id, id)] = seg
        id += 1
    return segments_w_id


if __name__ == "__main__":
    # os.chdir(sys.path[0]+'/..')
    args = get_parser().parse_args()
    args.threshold *= 1e-3
    segments = []

    with (
        open(os.path.join(args.scp, "wav.scp"), encoding="utf-8") as wavscp,
        open(os.path.join(args.scp, "label"), encoding="utf-8") as label,
        open(
            os.path.join(args.scp, "segments.tmp"), "w", encoding="utf-8"
        ) as update_segments,
    ):
        for wav_line in wavscp:
            label_line = label.readline()
            if not label_line:
                raise ValueError(f"not match label and wav.scp in {args.scp}")

            wavline = wav_line.strip().split(" ")
            recording_id = wavline[0]
            path = " ".join(wavline[1:])
            phn_info = label_line.strip().split()[1:]
            temp_info = [
                LabelInfo(phn_info[i * 3], phn_info[i * 3 + 1], phn_info[i * 3 + 2])
                for i in range(len(phn_info) // 3)
            ]
            segments.append(
                make_segment(recording_id, temp_info, args.threshold, args.silence)
            )

        for file in segments:
            for key, val in file.items():
                segment_begin = f"{val[0][0]:.3f}"
                segment_end = f"{val[-1][1]:.3f}"

                update_segments.write(
                    "{} {} {} {}\n".format(
                        key, "_".join(key.split("_")[:-1]), segment_begin, segment_end
                    )
                )
