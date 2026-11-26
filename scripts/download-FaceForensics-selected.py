#!/usr/bin/env python3
# FaceForensics++ downloader with optional exact filename selection.
# Based on the official FaceForensics++ downloader.

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from os.path import join

from tqdm import tqdm

FILELIST_URL = "misc/filelist.json"
DEEPFAKES_DETECTION_URL = "misc/deepfake_detection_filenames.json"
DEEPFAKES_MODEL_NAMES = ["decoder_A.h5", "decoder_B.h5", "encoder.h5"]

DATASETS = {
    "original_youtube_videos": "misc/downloaded_youtube_videos.zip",
    "original_youtube_videos_info": "misc/downloaded_youtube_videos_info.zip",
    "original": "original_sequences/youtube",
    "DeepFakeDetection_original": "original_sequences/actors",
    "Deepfakes": "manipulated_sequences/Deepfakes",
    "DeepFakeDetection": "manipulated_sequences/DeepFakeDetection",
    "Face2Face": "manipulated_sequences/Face2Face",
    "FaceShifter": "manipulated_sequences/FaceShifter",
    "FaceSwap": "manipulated_sequences/FaceSwap",
    "NeuralTextures": "manipulated_sequences/NeuralTextures",
}

ALL_DATASETS = [
    "original", "DeepFakeDetection_original", "Deepfakes",
    "DeepFakeDetection", "Face2Face", "FaceShifter", "NeuralTextures",
]

COMPRESSION = ["raw", "c23", "c40"]
FILE_TYPES = ["videos", "masks", "models"]
SERVERS = ["EU", "EU2", "CA"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Downloads FaceForensics++ data with optional exact selection."
    )

    parser.add_argument("output_path", type=str)
    parser.add_argument(
        "-d", "--dataset", default="all",
        choices=list(DATASETS.keys()) + ["all"],
    )
    parser.add_argument(
        "-c", "--compression", default="raw", choices=COMPRESSION
    )
    parser.add_argument("-t", "--type", default="videos", choices=FILE_TYPES)
    parser.add_argument("-n", "--num_videos", type=int, default=None)
    parser.add_argument("--server", default="EU2", choices=SERVERS)
    parser.add_argument(
        "--selection-file",
        type=str,
        default=None,
        help="Text file containing exact video IDs, one per line (without .mp4).",
    )

    args = parser.parse_args()

    server_urls = {
        "EU": "http://canis.vc.in.tum.de:8100/",
        "EU2": "https://kaldir.vc.in.tum.de/faceforensics/",
        "CA": "http://falas.cmpt.sfu.ca:8100/",
    }

    server_url = server_urls[args.server]
    args.tos_url = server_url + "webpage/FaceForensics_TOS.pdf"
    args.base_url = server_url + "v3/"
    args.deepfakes_model_url = (
        args.base_url + "manipulated_sequences/Deepfakes/models/"
    )

    return args


def download_file(url, out_file, report_progress=False):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    if os.path.isfile(out_file):
        print("Skipping existing file:", out_file)
        return

    fd, temp_path = tempfile.mkstemp(dir=os.path.dirname(out_file))
    os.close(fd)

    try:
        if report_progress:
            urllib.request.urlretrieve(url, temp_path, reporthook)
        else:
            urllib.request.urlretrieve(url, temp_path)

        os.replace(temp_path, out_file)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def reporthook(count, block_size, total_size):
    if count == 0:
        reporthook.start = time.time()
        return

    downloaded = count * block_size
    percent = downloaded * 100 / total_size if total_size > 0 else 0

    sys.stdout.write(
        f"\rProgress: {min(percent, 100):.1f}% | "
        f"{downloaded / (1024 * 1024):.1f} MB"
    )
    sys.stdout.flush()


def download_files(filenames, base_url, output_path):
    os.makedirs(output_path, exist_ok=True)

    for filename in tqdm(filenames):
        download_file(base_url + filename, join(output_path, filename))


def main(args):
    print("FaceForensics++ Terms of Use:")
    print(args.tos_url)
    print("Read and agree to the terms before continuing.")

    if input("Type YES if you agree to the Terms of Use: ").strip() != "YES":
        print("Cancelled.")
        return

    if args.selection_file:
        if args.dataset != "Deepfakes":
            raise ValueError("--selection-file can only be used with -d Deepfakes.")

        if args.type != "videos":
            raise ValueError("--selection-file currently supports videos only.")

    datasets = [args.dataset] if args.dataset != "all" else ALL_DATASETS
    os.makedirs(args.output_path, exist_ok=True)

    for dataset in datasets:
        dataset_path = DATASETS[dataset]

        if dataset in (
            "original_youtube_videos",
            "original_youtube_videos_info",
        ):
            url = args.base_url + dataset_path
            name = (
                "downloaded_videos_info.zip"
                if dataset.endswith("_info")
                else "downloaded_videos.zip"
            )
            print("Downloading:", name)
            download_file(url, join(args.output_path, name), True)
            continue

        if "DeepFakeDetection" in dataset_path or "actors" in dataset_path:
            url = args.base_url + DEEPFAKES_DETECTION_URL
            data = json.loads(
                urllib.request.urlopen(url).read().decode()
            )
            filelist = (
                data["actors"]
                if "actors" in dataset_path
                else data["DeepFakesDetection"]
            )

        else:
            url = args.base_url + FILELIST_URL
            pairs = json.loads(
                urllib.request.urlopen(url).read().decode()
            )

            if "original" in dataset_path:
                filelist = [
                    name for pair in pairs for name in pair
                ]
            else:
                filelist = []

                for pair in pairs:
                    filelist.extend([
                        "_".join(pair),
                        "_".join(pair[::-1]),
                    ])

        if args.selection_file:
            with open(args.selection_file, "r") as f:
                selected = [
                    line.strip()
                    for line in f
                    if line.strip()
                ]

            if not selected:
                raise ValueError("The selection file is empty.")

            valid_names = set(filelist)
            invalid = sorted(set(selected) - valid_names)

            if invalid:
                raise ValueError(
                    f"Selection contains {len(invalid)} invalid IDs. "
                    f"Examples: {invalid[:5]}"
                )

            if len(selected) != len(set(selected)):
                raise ValueError("The selection file contains duplicate IDs.")

            filelist = selected

            print(
                f"Using exact selection: {len(filelist)} videos "
                f"from {args.selection_file}"
            )

        elif args.num_videos is not None:
            if args.num_videos < 1:
                raise ValueError("--num_videos must be at least 1")

            filelist = filelist[:args.num_videos]

        print(f'Downloading {args.type} for "{dataset_path}"')

        if args.type == "videos":
            base = (
                f"{args.base_url}{dataset_path}/"
                f"{args.compression}/videos/"
            )

            output = join(
                args.output_path,
                dataset_path,
                args.compression,
                "videos",
            )

            download_files(
                [name + ".mp4" for name in filelist],
                base,
                output,
            )

        elif args.type == "masks":
            if "original" in dataset:
                print("Masks are not available for original data; skipping.")
                continue

            if dataset == "FaceShifter":
                print("Masks are not available for FaceShifter; skipping.")
                continue

            base = f"{args.base_url}{dataset_path}/masks/videos/"
            output = join(
                args.output_path,
                dataset_path,
                "masks",
                "videos",
            )

            download_files(
                [name + ".mp4" for name in filelist],
                base,
                output,
            )

        else:
            if dataset != "Deepfakes":
                print("Models are only available for Deepfakes; skipping.")
                continue

            for folder in tqdm(filelist):
                base = args.deepfakes_model_url + folder + "/"
                output = join(
                    args.output_path,
                    dataset_path,
                    "models",
                    folder,
                )

                download_files(
                    DEEPFAKES_MODEL_NAMES,
                    base,
                    output,
                )


if __name__ == "__main__":
    main(parse_args())
