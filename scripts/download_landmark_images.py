import pandas as pd
import requests
import time
import random
from pathlib import Path
from urllib.parse import urlparse

IDS_PATH = Path("data/encyclopedic_vqa/image_lists/landmark_image_ids.txt")
METADATA_PATH = Path("data/encyclopedic_vqa/metadata/gldv2_train.csv")
OUTPUT_DIR = Path("data/encyclopedic_vqa/images/landmarks")
FAILED_PATH = Path("data/encyclopedic_vqa/metadata/failed_landmark_downloads.txt")
MISSING_PATH = Path("data/encyclopedic_vqa/metadata/missing_landmark_ids.txt")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FAILED_PATH.parent.mkdir(parents=True, exist_ok=True)

MAX_RETRIES = 5
MIN_DELAY = 4.0
MAX_DELAY = 6.0
WIKIMEDIA_THUMB_WIDTH = 960

required_ids = {
    line.strip()
    for line in IDS_PATH.read_text().splitlines()
    if line.strip()
}

print("=" * 70)
print("LANDMARK IMAGE DOWNLOAD")
print("=" * 70)
print(f"Required landmark images: {len(required_ids)}")

metadata = pd.read_csv(
    METADATA_PATH,
    dtype={
        "id": str,
        "url": str,
        "landmark_id": str,
    },
)

print(f"Total rows in GLDv2 metadata: {len(metadata)}")

subset = metadata[
    metadata["id"].isin(required_ids)
].copy()

matched_ids = set(subset["id"])
missing_ids = required_ids - matched_ids

print(f"Matched IDs in GLDv2 metadata: {len(subset)}")
print(f"Missing IDs: {len(missing_ids)}")

if missing_ids:
    MISSING_PATH.write_text(
        "\n".join(sorted(missing_ids))
    )
    print(f"Missing IDs saved to: {MISSING_PATH}")

HEADERS = {
    "User-Agent": (
        "EncyclopedicVQA-Research/1.0 "
        "(academic research; University of Hildesheim)"
    )
}

def get_download_url(url):
    if "upload.wikimedia.org" not in url:
        return url

    try:
        parsed = urlparse(url)
        parts = parsed.path.split("/")

        if len(parts) < 6:
            return url

        filename = parts[-1]
        base_path = "/".join(parts[:-1])

        thumb_path = (
            f"{base_path}/thumb/"
            f"{filename}/"
            f"{WIKIMEDIA_THUMB_WIDTH}px-{filename}"
        )

        return (
            f"{parsed.scheme}://"
            f"{parsed.netloc}"
            f"{thumb_path}"
        )

    except Exception:
        return url

def download_image(row):
    image_id = row["id"]
    original_url = row["url"]
    download_url = get_download_url(original_url)

    output_path = OUTPUT_DIR / f"{image_id}.jpg"
    temp_path = OUTPUT_DIR / f"{image_id}.jpg.part"

    if output_path.exists() and output_path.stat().st_size > 0:
        return "exists", image_id, original_url, download_url

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(
                random.uniform(
                    MIN_DELAY,
                    MAX_DELAY
                )
            )

            response = requests.get(
                download_url,
                headers=HEADERS,
                timeout=60,
                stream=True,
                allow_redirects=True,
            )

            if response.status_code == 429:
                retry_after = response.headers.get(
                    "Retry-After"
                )

                try:
                    wait_time = (
                        int(retry_after)
                        if retry_after
                        else 600
                    )
                except ValueError:
                    wait_time = 600

                print(
                    f"\n429 RATE LIMIT\n"
                    f"ID: {image_id}\n"
                    f"Attempt: {attempt}/{MAX_RETRIES}\n"
                    f"Wikimedia requested a wait of "
                    f"{wait_time} seconds.\n"
                )

                time.sleep(wait_time)
                continue

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type",
                ""
            )

            if not content_type.startswith("image/"):
                raise RuntimeError(
                    f"Unexpected content type: "
                    f"{content_type}"
                )

            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        f.write(chunk)

            if (
                not temp_path.exists()
                or temp_path.stat().st_size == 0
            ):
                if temp_path.exists():
                    temp_path.unlink()

                raise RuntimeError(
                    "Downloaded file is empty"
                )

            temp_path.replace(output_path)

            return (
                "downloaded",
                image_id,
                original_url,
                download_url,
            )

        except Exception as e:
            if temp_path.exists():
                temp_path.unlink()

            if attempt == MAX_RETRIES:
                return (
                    f"failed: {e}",
                    image_id,
                    original_url,
                    download_url,
                )

            wait_time = 10 * attempt

            print(
                f"\nRETRYING\n"
                f"ID: {image_id}\n"
                f"Attempt: {attempt}/{MAX_RETRIES}\n"
                f"Reason: {e}\n"
                f"Waiting {wait_time} seconds...\n"
            )

            time.sleep(wait_time)

    return (
        "failed: maximum retries reached",
        image_id,
        original_url,
        download_url,
    )

rows = subset.to_dict("records")

newly_downloaded = 0
existing = 0
failed = 0
failed_downloads = []

total = len(rows)

for i, row in enumerate(rows, start=1):
    (
        status,
        image_id,
        original_url,
        download_url,
    ) = download_image(row)

    if status == "downloaded":
        newly_downloaded += 1

    elif status == "exists":
        existing += 1

    else:
        failed += 1

        failed_downloads.append(
            f"{image_id}\t"
            f"{original_url}\t"
            f"{download_url}\t"
            f"{status}"
        )

        print(
            f"\nFAILED\n"
            f"ID: {image_id}\n"
            f"Original URL: {original_url}\n"
            f"Download URL: {download_url}\n"
            f"Reason: {status}\n"
        )

    if i % 50 == 0 or i == total:
        available = newly_downloaded + existing

        print(
            f"{i}/{total} processed | "
            f"downloaded={newly_downloaded} | "
            f"existing={existing} | "
            f"failed={failed} | "
            f"available={available}"
        )

if failed_downloads:
    FAILED_PATH.write_text(
        "\n".join(failed_downloads)
    )

    print(
        f"\nFailed downloads saved to: "
        f"{FAILED_PATH}"
    )
elif FAILED_PATH.exists():
    FAILED_PATH.unlink()

total_available = newly_downloaded + existing

print("\n" + "=" * 70)
print("DOWNLOAD SUMMARY")
print("=" * 70)
print(f"Required images:       {len(required_ids)}")
print(f"Matched metadata:      {len(subset)}")
print(f"Newly downloaded:      {newly_downloaded}")
print(f"Already existed:       {existing}")
print(f"Failed downloads:      {failed}")
print(f"Missing from metadata: {len(missing_ids)}")
print(f"Total available:       {total_available}")
print("=" * 70)