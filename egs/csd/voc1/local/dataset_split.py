import argparse
import os
import shutil
from collections.abc import Callable

UTT_PREFIX = "csd"
DEV_LIST = ["046"]
TEST_LIST = ["047", "048", "049", "050"]


def train_check(song: str) -> bool:
    return not test_check(song) and not dev_check(song)


def dev_check(song: str) -> bool:
    return any(dev in song for dev in DEV_LIST)


def test_check(song: str) -> bool:
    return any(test in song for test in TEST_LIST)


def pack_zero(string: str, size: int = 20) -> str:
    if len(string) < size:
        string = "0" * (size - len(string)) + string
    return string


def makedir(data_url: str) -> None:
    if os.path.exists(data_url):
        shutil.rmtree(data_url)

    os.makedirs(data_url)


def process_text_info(text: str) -> tuple[str, str]:
    with open(text, encoding="utf-8") as info:
        label_info = []
        text_info = []
        for line in info.readlines():
            line = line.strip().split(",")
            if line[0] == "start":
                continue
            label_info.append(f"{float(line[0])} {float(line[1])} {line[3].strip()}")
            text_info.append(line[3].strip())
        return " ".join(label_info), " ".join(text_info)


def process_subset(
    src_data: str,
    subset: str,
    check_func: Callable[[str], bool],
    dump_dir: str,
    fs: int,
) -> None:
    os.listdir(src_data)
    makedir(subset)
    with (
        open(os.path.join(subset, "wav.scp"), "w", encoding="utf-8") as wavscp,
        open(os.path.join(subset, "label"), "w", encoding="utf-8") as label_scp,
    ):
        for csv in os.listdir(os.path.join(src_data, "csv")):
            if not os.path.isfile(os.path.join(src_data, "csv", csv)):
                continue
            if not check_func(csv):
                continue
            song_name = csv[:-4]
            utt_id = f"{UTT_PREFIX}_{pack_zero(song_name)}"
            cmd = "sox -t wavpcm {} -c 1 -t wavpcm -b 16 -r {} {}".format(
                os.path.join(src_data, "wav", f"{song_name}.wav"),
                fs,
                os.path.join(dump_dir, f"{song_name}.wav"),
            )
            os.system(cmd)
            wavscp.write(
                "{} {}\n".format(
                    utt_id,
                    os.path.abspath(os.path.join(dump_dir, f"{song_name}.wav")),
                )
            )
            label_info, _text_info = process_text_info(
                os.path.join(src_data, "csv", f"{song_name}.csv")
            )
            label_scp.write(f"{utt_id} {label_info}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Data for Oniku Database")
    parser.add_argument("src_data", type=str, help="source data directory")
    parser.add_argument("train", type=str, help="train set")
    parser.add_argument("dev", type=str, help="development set")
    parser.add_argument("test", type=str, help="test set")
    parser.add_argument(
        "wav_dumpdir", type=str, help=" wav dump directory (rebit)", default="wav_dump"
    )
    parser.add_argument("--fs", type=int, help="frame rate (Hz)", default=24000)
    args = parser.parse_args()

    # makedir(os.path.join(args.wav_dumpdir))
    process_subset(args.src_data, args.train, train_check, args.wav_dumpdir, args.fs)
    process_subset(args.src_data, args.dev, dev_check, args.wav_dumpdir, args.fs)
    process_subset(args.src_data, args.test, test_check, args.wav_dumpdir, args.fs)
