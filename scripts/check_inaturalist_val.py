import json
import pandas as pd
from pathlib import Path

IDS_PATH = Path(
    "data/encyclopedic_vqa/image_lists/inaturalist_image_ids.txt"
)

VAL_JSON_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/val.json"
)

OUTPUT_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/inaturalist_val_matches.csv"
)

MISSING_PATH = Path(
    "data/encyclopedic_vqa/metadata/inaturalist/inaturalist_missing_after_val.txt"
)

required_ids = {
    line.strip()
    for line in IDS_PATH.read_text().splitlines()
    if line.strip()
}

print("=" * 70)
print("iNATURALIST VALIDATION ID CHECK")
print("=" * 70)

print(f"Required Encyclopedic-VQA images: {len(required_ids)}")

print("\nLoading val.json...")

with open(VAL_JSON_PATH, "r") as f:
    data = json.load(f)

print("val.json loaded.")

print("\nTop-level keys:")
print(list(data.keys()))

images = data["images"]

print(f"\nImages listed in val.json: {len(images)}")

matches = []

for image in images:
    image_id = str(image["id"])

    if image_id in required_ids:
        matches.append({
            "image_id": image_id,
            "file_name": image["file_name"],
        })

matched_ids = {
    row["image_id"]
    for row in matches
}

missing_ids = required_ids - matched_ids

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

pd.DataFrame(matches).to_csv(
    OUTPUT_PATH,
    index=False
)

if missing_ids:
    MISSING_PATH.write_text(
        "\n".join(sorted(missing_ids))
    )
elif MISSING_PATH.exists():
    MISSING_PATH.unlink()

print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)

print(f"Required IDs:       {len(required_ids)}")
print(f"Found in val.json:  {len(matched_ids)}")
print(f"Still missing:      {len(missing_ids)}")

print(f"\nMatches saved to:")
print(OUTPUT_PATH)

if missing_ids:
    print(f"\nMissing IDs saved to:")
    print(MISSING_PATH)

print("\nFirst 10 matches:")

for row in matches[:10]:
    print(
        f"{row['image_id']} -> "
        f"{row['file_name']}"
    )

if missing_ids:
    print("\nFirst 20 missing IDs:")

    for image_id in sorted(missing_ids)[:20]:
        print(image_id)

print("=" * 70)