# import subprocess
# import time
# from pathlib import Path

# IDS_PATH = Path(
#     "data/encyclopedic_vqa/image_lists/landmark_image_ids.txt"
# )

# OUTPUT_DIR = Path(
#     "data/encyclopedic_vqa/images/landmarks"
# )

# FAILED_PATH = Path(
#     "data/encyclopedic_vqa/metadata/failed_all_landmarks_kaggle.txt"
# )

# COMPETITION = "landmark-recognition-2021"

# MAX_RETRIES = 3
# RETRY_DELAY = 5

# OUTPUT_DIR.mkdir(
#     parents=True,
#     exist_ok=True
# )

# FAILED_PATH.parent.mkdir(
#     parents=True,
#     exist_ok=True
# )

# image_ids = [
#     line.strip()
#     for line in IDS_PATH.read_text().splitlines()
#     if line.strip()
# ]

# print("=" * 70)
# print("DOWNLOAD ALL LANDMARK IMAGES FROM KAGGLE")
# print("=" * 70)

# print(
#     f"Required landmark images: "
#     f"{len(image_ids)}"
# )

# downloaded = 0
# existing = 0
# failed = 0

# failed_ids = []

# for i, image_id in enumerate(
#     image_ids,
#     start=1
# ):
#     output_path = (
#         OUTPUT_DIR /
#         f"{image_id}.jpg"
#     )

#     if (
#         output_path.exists()
#         and output_path.stat().st_size > 0
#     ):
#         existing += 1

#         if (
#             i % 25 == 0
#             or i == len(image_ids)
#         ):
#             print(
#                 f"{i}/{len(image_ids)} | "
#                 f"downloaded={downloaded} | "
#                 f"existing={existing} | "
#                 f"failed={failed}"
#             )

#         continue

#     first = image_id[0]
#     second = image_id[1]
#     third = image_id[2]

#     kaggle_path = (
#         f"train/"
#         f"{first}/"
#         f"{second}/"
#         f"{third}/"
#         f"{image_id}.jpg"
#     )

#     success = False
#     last_error = ""

#     for attempt in range(
#         1,
#         MAX_RETRIES + 1
#     ):
#         command = [
#             "kaggle",
#             "competitions",
#             "download",
#             "-c",
#             COMPETITION,
#             "-f",
#             kaggle_path,
#             "-p",
#             str(OUTPUT_DIR),
#         ]

#         result = subprocess.run(
#             command,
#             stdout=subprocess.PIPE,
#             stderr=subprocess.PIPE,
#             text=True,
#         )

#         if (
#             result.returncode == 0
#             and output_path.exists()
#             and output_path.stat().st_size > 0
#         ):
#             downloaded += 1
#             success = True
#             break

#         last_error = (
#             result.stderr.strip()
#             or result.stdout.strip()
#         )

#         if attempt < MAX_RETRIES:
#             print(
#                 f"Retrying {image_id} | "
#                 f"attempt {attempt}/{MAX_RETRIES}"
#             )

#             time.sleep(RETRY_DELAY)

#     if not success:
#         failed += 1
#         failed_ids.append(image_id)

#         print(
#             f"\nFAILED: {image_id}"
#         )

#         if last_error:
#             print(last_error)

#     if (
#         i % 25 == 0
#         or i == len(image_ids)
#     ):
#         print(
#             f"\n{i}/{len(image_ids)} | "
#             f"downloaded={downloaded} | "
#             f"existing={existing} | "
#             f"failed={failed}"
#         )

# if failed_ids:
#     FAILED_PATH.write_text(
#         "\n".join(failed_ids)
#     )

# elif FAILED_PATH.exists():
#     FAILED_PATH.unlink()

# total_available = (
#     downloaded + existing
# )

# print("\n" + "=" * 70)
# print("DOWNLOAD SUMMARY")
# print("=" * 70)

# print(
#     f"Required:           "
#     f"{len(image_ids)}"
# )

# print(
#     f"Newly downloaded:  "
#     f"{downloaded}"
# )

# print(
#     f"Already existing:   "
#     f"{existing}"
# )

# print(
#     f"Failed:             "
#     f"{failed}"
# )

# print(
#     f"Total available:    "
#     f"{total_available}"
# )

# if failed_ids:
#     print(
#         "\nFailed IDs saved to:"
#     )

#     print(FAILED_PATH)

# print("=" * 70)

import subprocess
import time
from pathlib import Path

IDS_PATH = Path("data/encyclopedic_vqa/image_lists/landmark_image_ids.txt")
OUTPUT_DIR = Path("data/encyclopedic_vqa/images/landmarks")
FAILED_PATH = Path("data/encyclopedic_vqa/metadata/failed_all_landmarks_kaggle.txt")

COMPETITION = "landmark-recognition-2021"

REQUEST_DELAY = 4
RATE_LIMIT_WAIT = 900
MAX_RETRIES = 5

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FAILED_PATH.parent.mkdir(parents=True, exist_ok=True)

image_ids = [
    line.strip()
    for line in IDS_PATH.read_text().splitlines()
    if line.strip()
]

print("=" * 70)
print("DOWNLOAD ALL LANDMARK IMAGES FROM KAGGLE")
print("=" * 70)
print(f"Required landmark images: {len(image_ids)}")

downloaded = 0
existing = 0
failed = 0
failed_ids = []

for i, image_id in enumerate(image_ids, start=1):
    output_path = OUTPUT_DIR / f"{image_id}.jpg"

    if output_path.exists() and output_path.stat().st_size > 0:
        existing += 1

        if i % 25 == 0 or i == len(image_ids):
            print(
                f"{i}/{len(image_ids)} | "
                f"downloaded={downloaded} | "
                f"existing={existing} | "
                f"failed={failed}"
            )

        continue

    kaggle_path = (
        f"train/"
        f"{image_id[0]}/"
        f"{image_id[1]}/"
        f"{image_id[2]}/"
        f"{image_id}.jpg"
    )

    success = False
    last_error = ""

    for attempt in range(1, MAX_RETRIES + 1):
        command = [
            "kaggle",
            "competitions",
            "download",
            "-c",
            COMPETITION,
            "-f",
            kaggle_path,
            "-p",
            str(OUTPUT_DIR),
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if (
            result.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 0
        ):
            downloaded += 1
            success = True

            time.sleep(REQUEST_DELAY)
            break

        last_error = (
            result.stderr.strip()
            or result.stdout.strip()
        )

        if "429" in last_error or "Too Many Requests" in last_error:
            print(
                f"\nRATE LIMITED: {image_id}"
            )
            print(
                f"Waiting {RATE_LIMIT_WAIT // 60} minutes "
                f"before retrying..."
            )

            time.sleep(RATE_LIMIT_WAIT)
            continue

        print(
            f"Retrying {image_id} | "
            f"attempt {attempt}/{MAX_RETRIES}"
        )

        time.sleep(10)

    if not success:
        failed += 1
        failed_ids.append(image_id)

        print(f"\nFAILED: {image_id}")

        if last_error:
            print(last_error)

    if i % 25 == 0 or i == len(image_ids):
        print(
            f"\n{i}/{len(image_ids)} | "
            f"downloaded={downloaded} | "
            f"existing={existing} | "
            f"failed={failed}"
        )

if failed_ids:
    FAILED_PATH.write_text(
        "\n".join(failed_ids)
    )

elif FAILED_PATH.exists():
    FAILED_PATH.unlink()

total_available = downloaded + existing

print("\n" + "=" * 70)
print("DOWNLOAD SUMMARY")
print("=" * 70)
print(f"Required:           {len(image_ids)}")
print(f"Newly downloaded:  {downloaded}")
print(f"Already existing:   {existing}")
print(f"Failed:             {failed}")
print(f"Total available:    {total_available}")

if failed_ids:
    print("\nFailed IDs saved to:")
    print(FAILED_PATH)

print("=" * 70)