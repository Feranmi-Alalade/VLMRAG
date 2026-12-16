from pathlib import Path

import pandas as pd


TEST_CSV = Path("data/encyclopedic_vqa/test.csv")

INAT_DIR = Path(
    "data/encyclopedic_vqa/images/inaturalist"
)

LANDMARK_DIR = Path(
    "data/encyclopedic_vqa/images/landmarks"
)

OUTPUT_CSV = Path(
    "data/encyclopedic_vqa/b0_available_test.csv"
)


print("=" * 70)
print("BUILD AVAILABLE B0 SUBSET")
print("=" * 70)


# --------------------------------------------------
# Load Encyclopedic-VQA test set
# --------------------------------------------------

df = pd.read_csv(
    TEST_CSV,
    dtype={
        "dataset_image_ids": str,
    },
)

print(
    f"Original questions: "
    f"{len(df)}"
)


# --------------------------------------------------
# Check whether each required image exists
# --------------------------------------------------

def image_exists(row):
    image_id = str(
        row["dataset_image_ids"]
    )

    dataset_name = str(
        row["dataset_name"]
    )

    if dataset_name == "inaturalist":
        image_path = (
            INAT_DIR /
            f"{image_id}.jpg"
        )

    elif dataset_name == "landmarks":
        image_path = (
            LANDMARK_DIR /
            f"{image_id}.jpg"
        )

    else:
        return False

    return (
        image_path.exists()
        and image_path.stat().st_size > 0
    )


df["image_available"] = df.apply(
    image_exists,
    axis=1,
)


# --------------------------------------------------
# Keep only rows whose image exists
# --------------------------------------------------

available_df = df[
    df["image_available"]
].copy()

available_df = available_df.drop(
    columns=["image_available"]
)


# --------------------------------------------------
# Save subset
# --------------------------------------------------

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)

available_df.to_csv(
    OUTPUT_CSV,
    index=False,
)


# --------------------------------------------------
# Statistics
# --------------------------------------------------

inat = available_df[
    available_df["dataset_name"]
    == "inaturalist"
]

landmarks = available_df[
    available_df["dataset_name"]
    == "landmarks"
]


print("\n" + "=" * 70)
print("AVAILABLE B0 DATA")
print("=" * 70)

print(
    f"Total available questions: "
    f"{len(available_df)}"
)

print()

print(
    f"iNaturalist questions:      "
    f"{len(inat)}"
)

print(
    f"iNaturalist unique images:  "
    f"{inat['dataset_image_ids'].nunique()}"
)

print()

print(
    f"Landmark questions:         "
    f"{len(landmarks)}"
)

print(
    f"Landmark unique images:     "
    f"{landmarks['dataset_image_ids'].nunique()}"
)

print()

print(
    f"Total unique images:        "
    f"{available_df['dataset_image_ids'].nunique()}"
)

print(
    f"Questions excluded:         "
    f"{len(df) - len(available_df)}"
)

print()

print(
    f"Saved to: "
    f"{OUTPUT_CSV}"
)

print("=" * 70)