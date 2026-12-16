import csv
import tarfile
from pathlib import Path

MATCHES_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/inaturalist_val_matches.csv"
)

ARCHIVE_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/val.tar.gz"
)

OUTPUT_DIR = Path(
    "data/encyclopedic_vqa/images/inaturalist"
)

FAILED_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/"
    "missing_after_extraction.txt"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

required = {}

with open(MATCHES_PATH, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        image_id = row["image_id"]
        file_name = row["file_name"]

        required[file_name] = image_id

print("=" * 70)
print("EXTRACT REQUIRED iNATURALIST IMAGES")
print("=" * 70)

print(
    f"Required images: "
    f"{len(required)}"
)

print("\nOpening archive...")

found_ids = set()

with tarfile.open(
    ARCHIVE_PATH,
    "r:gz"
) as tar:

    members_processed = 0

    for member in tar:

        members_processed += 1

        if not member.isfile():
            continue

        archive_name = member.name

        if archive_name not in required:
            continue

        image_id = required[
            archive_name
        ]

        source = tar.extractfile(member)

        if source is None:
            continue

        output_path = (
            OUTPUT_DIR /
            f"{image_id}.jpg"
        )

        with open(
            output_path,
            "wb"
        ) as out:
            out.write(
                source.read()
            )

        found_ids.add(image_id)

        print(
            f"{len(found_ids)}/"
            f"{len(required)} extracted | "
            f"{image_id}"
        )

        if len(found_ids) == len(required):
            break

required_ids = set(
    required.values()
)

missing_ids = (
    required_ids - found_ids
)

if missing_ids:
    FAILED_PATH.write_text(
        "\n".join(
            sorted(missing_ids)
        )
    )

elif FAILED_PATH.exists():
    FAILED_PATH.unlink()

print("\n" + "=" * 70)
print("EXTRACTION SUMMARY")
print("=" * 70)

print(
    f"Required:   "
    f"{len(required_ids)}"
)

print(
    f"Extracted:  "
    f"{len(found_ids)}"
)

print(
    f"Missing:    "
    f"{len(missing_ids)}"
)

print(
    f"Output:     "
    f"{OUTPUT_DIR}"
)

if missing_ids:
    print(
        "\nMissing IDs saved to:"
    )

    print(
        FAILED_PATH
    )

print("=" * 70)