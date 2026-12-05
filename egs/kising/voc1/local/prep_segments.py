#!/usr/bin/env python3
import argparse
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


def pack_zero(file_id: str, number: int | str, length: int = 4) -> str:
    number = str(number)
    return file_id + "_" + "0" * (length - len(number)) + number


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare segments from HTS-style alignment files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scp", type=str, help="scp folder")
    return parser


def make_segment(
    file_id: str, labels: list[LabelInfo]
) -> dict[str, list[tuple[float, float, str]]]:
    segments = []
    segment = SegInfo()
    running_end = 0
    for label in labels:
        if float(running_end) + 1 < float(label.start) and len(segment.segs) > 0:
            segments.append(segment.segs)
            segment = SegInfo()
        segment.add(label.start, label.end, label.label_id)
        running_end = label.end

    if len(segment.segs) > 0:
        segments.append(segment.segs)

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
            segments.append(make_segment(recording_id, temp_info))

        for file in segments:
            for key, val in file.items():
                segment_begin = f"{val[0][0]:.3f}"
                segment_end = f"{val[-1][1]:.3f}"

                update_segments.write(
                    "{} {} {} {}\n".format(
                        key, "_".join(key.split("_")[:-1]), segment_begin, segment_end
                    )
                )
