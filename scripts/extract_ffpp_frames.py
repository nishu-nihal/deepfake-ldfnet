import cv2
import csv
from pathlib import Path

ROOT = Path("datasets/ffpp_expanded")
OUTPUT = ROOT / "frames"
MANIFEST = ROOT / "manifests" / "extracted_frames.csv"

SOURCES = {
    "real": ROOT / "original_sequences" / "youtube" / "c23" / "videos",
    "fake": ROOT / "manipulated_sequences" / "Deepfakes" / "c23" / "videos",
}

FRAMES_PER_VIDEO = 10
JPEG_QUALITY = 90


def extract_video(video_path, label, output_dir, writer):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"WARNING: Could not open {video_path}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print(f"WARNING: Invalid frame count: {video_path}")
        cap.release()
        return 0

    # Sample frames evenly, avoiding the first and last frame.
    positions = [
        round(x)
        for x in __import__("numpy").linspace(
            0, total_frames - 1, FRAMES_PER_VIDEO + 2
        )[1:-1]
    ]

    video_id = video_path.stem
    saved = 0

    for frame_number in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success or frame is None:
            continue

        filename = f"{video_id}_frame_{frame_number:06d}.jpg"
        output_path = output_dir / filename

        if not output_path.exists():
            success = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            if not success:
                print(f"WARNING: Could not save {output_path}")
                continue

        writer.writerow([
            str(output_path),
            label,
            video_id,
            frame_number,
        ])
        saved += 1

    cap.release()
    return saved


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    total_saved = 0

    with MANIFEST.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "image_path",
            "label",
            "source_video_id",
            "frame_number",
        ])

        for label, video_dir in SOURCES.items():
            output_dir = OUTPUT / label
            output_dir.mkdir(parents=True, exist_ok=True)

            videos = sorted(video_dir.glob("*.mp4"))

            print(f"\nProcessing {label}: {len(videos)} videos")

            for index, video_path in enumerate(videos, start=1):
                saved = extract_video(
                    video_path,
                    label,
                    output_dir,
                    writer,
                )
                total_saved += saved

                print(
                    f"\r{index}/{len(videos)} videos | "
                    f"Frames saved: {total_saved}",
                    end="",
                    flush=True,
                )

            print()

    print(f"\nExtraction complete. Total frames: {total_saved}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
