import pandas as pd
from pathlib import Path

TEST_PATH = "data/encyclopedic_vqa/test.csv"
OUTPUT_DIR = Path("data/encyclopedic_vqa/image_lists")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(
    TEST_PATH,
    dtype={"dataset_image_ids": str}
)

# Separate datasets
inat = test[test["dataset_name"] == "inaturalist"]
landmarks = test[test["dataset_name"] == "landmarks"]

# Unique image IDs
inat_ids = (
    inat["dataset_image_ids"]
    .dropna()
    .drop_duplicates()
    .sort_values()
)

landmark_ids = (
    landmarks["dataset_image_ids"]
    .dropna()
    .drop_duplicates()
    .sort_values()
)

# Save lists
inat_ids.to_csv(
    OUTPUT_DIR / "inaturalist_image_ids.txt",
    index=False,
    header=False
)

landmark_ids.to_csv(
    OUTPUT_DIR / "landmark_image_ids.txt",
    index=False,
    header=False
)

print("=" * 60)
print("IMAGE LISTS CREATED")
print("=" * 60)

print(f"iNaturalist unique images: {len(inat_ids)}")
print(f"Landmark unique images:    {len(landmark_ids)}")
print(f"Total unique images:       {len(inat_ids) + len(landmark_ids)}")

print("\nSaved to:")
print(OUTPUT_DIR / "inaturalist_image_ids.txt")
print(OUTPUT_DIR / "landmark_image_ids.txt")