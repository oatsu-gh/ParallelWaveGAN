import argparse
import os
import shutil
from collections.abc import Callable

UTT_PREFIX = "ofuton"
DEV_LIST = [
    "chatsumi",
    "my_grandfathers_clock_3_2",
    "haruyo_koi",
    "momiji",
    "tetsudou_shouka",
]
TEST_LIST = [
    "usagito_kame",
    "my_grandfathers_clock_1_2",
    "antagata_dokosa",
    "momotarou",
    "furusato",
]


def train_check(song: str) -> bool:
    return (song not in DEV_LIST) and (song not in TEST_LIST)


def dev_check(song: str) -> bool:
    return song in DEV_LIST


def test_check(song: str) -> bool:
    return song in TEST_LIST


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
            line = line.strip().split()
            label_info.append(
                f"{float(line[0]) / 1e7} {float(line[1]) / 1e7} {line[2].strip()}"
            )
            text_info.append(line[2].strip())
        return " ".join(label_info), " ".join(text_info)


def process_subset(
    src_data: str, subset: str, check_func: Callable[[str], bool], fs: int
) -> None:
    subfolder = os.listdir(src_data)
    makedir(subset)
    with (
        open(os.path.join(subset, "wav.scp"), "w", encoding="utf-8") as wavscp,
        open(os.path.join(subset, "utt2spk"), "w", encoding="utf-8") as utt2spk,
        open(os.path.join(subset, "label"), "w", encoding="utf-8") as label_scp,
    ):
        fixed_data = os.path.join(subset, "fix_byte")
        makedir(fixed_data)

        for folder in subfolder:
            if not os.path.isdir(os.path.join(src_data, folder)):
                continue
            if not check_func(folder):
                continue
            utt_id = f"{UTT_PREFIX}_{pack_zero(folder)}"

            makedir(os.path.join(fixed_data, folder))
            cmd = (
                f"sox {os.path.join(src_data, folder, folder)}.wav -c 1 -t wavpcm -b 16 -r"
                f" {fs} {os.path.join(fixed_data, folder, folder)}_bits16.wav"
            )
            print(f"cmd: {cmd}")
            os.system(cmd)

            wavscp.write(
                "{} {}\n".format(
                    utt_id, os.path.join(fixed_data, folder, f"{folder}_bits16.wav")
                )
            )
            utt2spk.write(f"{utt_id} {UTT_PREFIX}\n")
            label_info, _text_info = process_text_info(
                os.path.join(src_data, folder, f"{folder}.lab")
            )
            label_scp.write(f"{utt_id} {label_info}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Data for Ofuton Database")
    parser.add_argument("src_data", type=str, help="source data directory")
    parser.add_argument("train", type=str, help="train set")
    parser.add_argument("dev", type=str, help="development set")
    parser.add_argument("test", type=str, help="test set")
    parser.add_argument("--fs", type=int, help="frame rate (Hz)")
    args = parser.parse_args()

    process_subset(args.src_data, args.train, train_check, args.fs)
    process_subset(args.src_data, args.dev, dev_check, args.fs)
    process_subset(args.src_data, args.test, test_check, args.fs)
