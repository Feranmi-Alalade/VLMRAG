import argparse
import csv
import shutil
import tarfile
import time
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "infoseek"
METADATA_DIR = DATA_DIR / "metadata"
IMAGE_DIR = DATA_DIR / "images"

IDS_PATH = METADATA_DIR / "image_ids.txt"
MISSING_PATH = METADATA_DIR / "missing_image_ids.txt"
CHECKPOINT_PATH = METADATA_DIR / "completed_shards.txt"
MANIFEST_PATH = METADATA_DIR / "downloaded_images.csv"

REPO_ID = "ychenNLP/oven"

PRIMARY_SHARDS = [
    "shard07.tar",
    "shard06.tar",
    "shard04.tar",
    "shard05.tar",
    "shard08.tar",
]

OTHER_SHARDS = [
    "shard01.tar",
    "shard02.tar",
    "shard03.tar",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
}


# ============================================================
# Helper functions
# ============================================================

def get_downloaded_images():

    downloaded = {}

    for path in IMAGE_DIR.iterdir():

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and path.stat().st_size > 0
        ):
            downloaded[path.stem] = path

    return downloaded


def save_status(required_ids):

    downloaded = get_downloaded_images()

    missing = required_ids - downloaded.keys()

    MISSING_PATH.write_text(
        "\n".join(sorted(missing))
        + ("\n" if missing else "")
    )

    with open(MANIFEST_PATH, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["image_id", "image_path"])

        for image_id in sorted(required_ids & downloaded.keys()):

            writer.writerow([
                image_id,
                downloaded[image_id].relative_to(ROOT)
            ])

    return missing


def load_completed_shards():

    if CHECKPOINT_PATH.exists():

        return set(
            CHECKPOINT_PATH.read_text().splitlines()
        )

    return set()


def mark_shard_completed(shard):

    with open(CHECKPOINT_PATH, "a") as f:
        f.write(shard + "\n")


# ============================================================
# Stream and extract a TAR archive
# ============================================================

def extract_shard(
    shard,
    required_ids,
    remaining,
    headers
):

    url = hf_hub_url(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=shard
    )

    print("\n" + "=" * 65, flush=True)
    print(f"Processing: {shard}", flush=True)
    print(f"Remaining images: {len(remaining):,}", flush=True)
    print("=" * 65, flush=True)

    extracted = 0
    scanned = 0
    last_report = time.monotonic()

    with requests.get(
        url,
        headers=headers,
        stream=True,
        timeout=(30, 180)
    ) as response:

        response.raise_for_status()

        with tarfile.open(
            fileobj=response.raw,
            mode="r|*",
            bufsize=1024 * 1024
        ) as archive:

            for member in archive:

                if not member.isfile():
                    continue

                scanned += 1

                member_path = Path(member.name)

                image_id = member_path.stem
                extension = member_path.suffix.lower()

                if (
                    image_id in remaining
                    and extension in IMAGE_EXTENSIONS
                    and member.size > 0
                ):

                    if extension == ".jpeg":
                        extension = ".jpg"

                    output_path = (
                        IMAGE_DIR / f"{image_id}{extension}"
                    )

                    temp_path = output_path.with_suffix(
                        output_path.suffix + ".part"
                    )

                    source = archive.extractfile(member)

                    if source is not None:

                        with source, open(temp_path, "wb") as target:

                            shutil.copyfileobj(
                                source,
                                target,
                                length=1024 * 1024
                            )

                        if temp_path.stat().st_size != member.size:

                            temp_path.unlink(missing_ok=True)

                            raise IOError(
                                f"Incomplete image: {image_id}"
                            )

                        temp_path.replace(output_path)

                        remaining.remove(image_id)
                        extracted += 1

                # Report progress every 30 seconds.

                now = time.monotonic()

                if now - last_report >= 30:

                    total_downloaded = (
                        len(required_ids) - len(remaining)
                    )

                    percentage = (
                        100 * total_downloaded / len(required_ids)
                    )

                    scanned_gib = (
                        member.offset_data / 1024**3
                    )

                    print(
                        f"{shard} | "
                        f"Scanned: {scanned:,} files | "
                        f"Archive position: {scanned_gib:.2f} GiB | "
                        f"Extracted from shard: {extracted:,} | "
                        f"Total: {total_downloaded:,}/"
                        f"{len(required_ids):,} "
                        f"({percentage:.2f}%)",
                        flush=True
                    )

                    last_report = now

                if not remaining:
                    break

    mark_shard_completed(shard)

    print(f"\nFinished: {shard}", flush=True)
    print(f"Extracted images: {extracted:,}", flush=True)
    print(f"Remaining images: {len(remaining):,}", flush=True)


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--all-shards",
        action="store_true",
        help="Also search the three remaining OVEN shards."
    )

    parser.add_argument(
        "--rescan",
        action="store_true",
        help="Ignore previously completed shard checkpoints."
    )

    args = parser.parse_args()

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    required_ids = {
        line.strip()
        for line in IDS_PATH.read_text().splitlines()
        if line.strip()
    }

    if not required_ids:
        raise ValueError("The required image ID list is empty.")

    downloaded = get_downloaded_images()

    remaining = required_ids - downloaded.keys()

    if args.rescan:
        CHECKPOINT_PATH.unlink(missing_ok=True)

    completed_shards = load_completed_shards()

    shards = PRIMARY_SHARDS.copy()

    if args.all_shards:
        shards.extend(OTHER_SHARDS)

    print("Required images:", len(required_ids))
    print("Already downloaded:", len(required_ids & downloaded.keys()))
    print("Remaining images:", len(remaining))
    print("Completed shards:", sorted(completed_shards))
    print("Candidate archives:", shards)

    try:

        if remaining:

            headers = build_hf_headers(token=True)

            for shard in shards:

                if not remaining:
                    break

                if shard in completed_shards:

                    print(f"Skipping completed shard: {shard}")
                    continue

                extract_shard(
                    shard,
                    required_ids,
                    remaining,
                    headers
                )

    finally:

        missing = save_status(required_ids)

        print("\n" + "=" * 65)
        print("EXTRACTION SUMMARY")
        print("=" * 65)

        print("Required images:", len(required_ids))
        print("Downloaded images:", len(required_ids) - len(missing))
        print("Missing images:", len(missing))

        print("\nMissing IDs:", MISSING_PATH)
        print("Image manifest:", MANIFEST_PATH)

        if not missing:
            print("\nAll required image files are present.")
        else:
            print("\nSome images are still missing.")


if __name__ == "__main__":
    main()