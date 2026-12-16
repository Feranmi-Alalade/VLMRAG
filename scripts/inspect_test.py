import pandas as pd

# Load the test split
test = pd.read_csv("data/encyclopedic_vqa/test.csv")

print("=" * 80)
print("TEST DATASET OVERVIEW")
print("=" * 80)

print("\nSHAPE:")
print(test.shape)

print("\nCOLUMNS:")
print(test.columns.tolist())

print("\nDATASET COUNTS:")
print(test["dataset_name"].value_counts())

print("\nDATASET_IMAGE_IDS DTYPE:")
print(test["dataset_image_ids"].dtype)

print("\nFIRST 5 IMAGE ID ROWS:")
print(
    test[
        [
            "dataset_name",
            "dataset_image_ids"
        ]
    ].head()
)

print("\n" + "=" * 80)
print("INATURALIST EXAMPLES")
print("=" * 80)

inaturalist = test[test["dataset_name"] == "inaturalist"]

print("\nFIRST 5 INATURALIST IMAGE IDS:")
print(
    inaturalist[
        [
            "dataset_name",
            "dataset_image_ids"
        ]
    ].head()
)

print("\nFIRST FULL INATURALIST ROW:")
print(inaturalist.iloc[0].to_dict())

print("\n" + "=" * 80)
print("LANDMARK EXAMPLES")
print("=" * 80)

landmarks = test[test["dataset_name"] == "landmarks"]

print("\nFIRST 5 LANDMARK IMAGE IDS:")
print(
    landmarks[
        [
            "dataset_name",
            "dataset_image_ids"
        ]
    ].head()
)

print("\nFIRST FULL LANDMARK ROW:")
print(landmarks.iloc[0].to_dict())

print("\n" + "=" * 80)
print("UNIQUE IMAGE COUNTS")
print("=" * 80)

print(
    "\nUnique iNaturalist image IDs:",
    inaturalist["dataset_image_ids"].nunique()
)

print(
    "Unique landmark image IDs:",
    landmarks["dataset_image_ids"].nunique()
)

print(
    "Total unique image IDs:",
    test["dataset_image_ids"].nunique()
)

print("\n" + "=" * 80)
print("MISSING VALUES")
print("=" * 80)

print(
    test[
        [
            "dataset_name",
            "dataset_image_ids"
        ]
    ].isna().sum()
)