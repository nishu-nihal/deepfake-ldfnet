
from pathlib import Path
import cv2

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "faces"

# Sample one frame approximately every 2 seconds.
FRAME_INTERVAL_SECONDS = 2.0

VIDEO_GROUPS = {
    "real": RAW_DIR / "original_sequences" / "youtube" / "c23" / "videos",
    "fake": RAW_DIR / "manipulated_sequences" / "Deepfakes" / "c23" / "videos",
}


def extract_frames(video_path: Path, output_folder: Path) -> int:
    """Extract sampled RGB frames from one video and save them as JPEGs."""
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print(f"WARNING: Could not open {video_path.name}")
        return 0

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        print(f"WARNING: Invalid FPS for {video_path.name}")
        capture.release()
        return 0

    frame_step = max(1, round(fps * FRAME_INTERVAL_SECONDS))
    output_folder.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_index = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_step == 0:
            # Resize frames to the 256x256 input size used by our pipeline.
            frame = cv2.resize(frame, (256, 256))
            output_path = output_folder / f"frame_{frame_index:06d}.jpg"

            if cv2.imwrite(str(output_path), frame):
                saved += 1

        frame_index += 1

    capture.release()
    return saved


def main():
    total_saved = 0

    for label, video_dir in VIDEO_GROUPS.items():
        if not video_dir.exists():
            print(f"WARNING: Video directory not found: {video_dir}")
            continue

        videos = sorted(video_dir.glob("*.mp4"))
        print(f"\n{label.upper()}: found {len(videos)} videos")

        for video_number, video_path in enumerate(videos, start=1):
            # Separate each video's frames to preserve video-level grouping.
            video_output_dir = OUTPUT_DIR / label / video_path.stem
            saved = extract_frames(video_path, video_output_dir)
            total_saved += saved
            print(
                f"[{video_number}/{len(videos)}] "
                f"{video_path.name}: saved {saved} frames"
            )

    print(f"\nDone. Total frames saved: {total_saved}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
