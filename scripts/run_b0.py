# import argparse
# import json
# from pathlib import Path

# import pandas as pd
# import torch
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForMultimodalLM


# # ============================================================
# # Arguments
# # ============================================================

# def parse_args():
#     parser = argparse.ArgumentParser(
#         description="Run B0 No-Retrieval inference for Encyclopedic-VQA."
#     )

#     parser.add_argument(
#         "--model-path",
#         type=str,
#         required=True,
#         help="Local path to the Qwen3-VL model.",
#     )

#     parser.add_argument(
#         "--test-csv",
#         type=str,
#         default="data/encyclopedic_vqa/b0_available_test.csv",
#         help="CSV containing questions to evaluate.",
#     )

#     parser.add_argument(
#         "--inaturalist-dir",
#         type=str,
#         default="data/encyclopedic_vqa/images/inaturalist",
#         help="Directory containing iNaturalist images.",
#     )

#     parser.add_argument(
#         "--landmarks-dir",
#         type=str,
#         default="data/encyclopedic_vqa/images/landmarks",
#         help="Directory containing landmark images.",
#     )

#     parser.add_argument(
#         "--output",
#         type=str,
#         required=True,
#         help="Output JSONL file.",
#     )

#     parser.add_argument(
#         "--max-new-tokens",
#         type=int,
#         default=64,
#         help="Maximum generated answer length.",
#     )

#     parser.add_argument(
#         "--limit",
#         type=int,
#         default=None,
#         help="Optional number of rows for testing.",
#     )

#     return parser.parse_args()


# # ============================================================
# # Find image
# # ============================================================

# def get_image_path(
#     dataset_name,
#     image_id,
#     inaturalist_dir,
#     landmarks_dir,
# ):
#     if dataset_name == "inaturalist":
#         return inaturalist_dir / f"{image_id}.jpg"

#     if dataset_name == "landmarks":
#         return landmarks_dir / f"{image_id}.jpg"

#     raise ValueError(
#         f"Unknown dataset_name: {dataset_name}"
#     )


# # ============================================================
# # Resume support
# # ============================================================

# def load_completed_rows(output_path):
#     completed = set()

#     if not output_path.exists():
#         return completed

#     with open(
#         output_path,
#         "r",
#         encoding="utf-8",
#     ) as f:
#         for line in f:
#             line = line.strip()

#             if not line:
#                 continue

#             try:
#                 record = json.loads(line)

#                 completed.add(
#                     int(record["row_index"])
#                 )

#             except Exception:
#                 continue

#     return completed


# # ============================================================
# # Main
# # ============================================================

# def main():
#     args = parse_args()

#     model_path = Path(args.model_path)
#     test_csv = Path(args.test_csv)

#     inaturalist_dir = Path(
#         args.inaturalist_dir
#     )

#     landmarks_dir = Path(
#         args.landmarks_dir
#     )

#     output_path = Path(args.output)

#     output_path.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     print("=" * 70)
#     print("B0 — NO RETRIEVAL")
#     print("=" * 70)

#     print(
#         f"Model:             {model_path}"
#     )

#     print(
#         f"Evaluation CSV:    {test_csv}"
#     )

#     print(
#         f"iNaturalist dir:   {inaturalist_dir}"
#     )

#     print(
#         f"Landmarks dir:     {landmarks_dir}"
#     )

#     print(
#         f"Output:            {output_path}"
#     )

#     # --------------------------------------------------------
#     # Load evaluation data
#     # --------------------------------------------------------

#     df = pd.read_csv(
#         test_csv,
#         dtype={
#             "dataset_image_ids": str,
#         },
#     )

#     # Preserve row number inside b0_available_test.csv
#     df["row_index"] = df.index

#     if args.limit is not None:
#         df = df.head(args.limit)

#     print()

#     print(
#         f"Questions selected: {len(df)}"
#     )

#     print(
#         f"Unique images:      "
#         f"{df['dataset_image_ids'].nunique()}"
#     )

#     print(
#         f"iNaturalist rows:   "
#         f"{(df['dataset_name'] == 'inaturalist').sum()}"
#     )

#     print(
#         f"Landmark rows:      "
#         f"{(df['dataset_name'] == 'landmarks').sum()}"
#     )

#     # --------------------------------------------------------
#     # Verify images
#     # --------------------------------------------------------

#     print("\nChecking images...")

#     missing_images = []

#     for _, row in df.iterrows():

#         image_id = str(
#             row["dataset_image_ids"]
#         )

#         dataset_name = str(
#             row["dataset_name"]
#         )

#         image_path = get_image_path(
#             dataset_name,
#             image_id,
#             inaturalist_dir,
#             landmarks_dir,
#         )

#         if (
#             not image_path.exists()
#             or image_path.stat().st_size == 0
#         ):
#             missing_images.append(
#                 str(image_path)
#             )

#     if missing_images:

#         print()

#         print(
#             f"ERROR: {len(missing_images)} "
#             f"question rows have missing images."
#         )

#         print("\nFirst missing images:")

#         for path in missing_images[:20]:
#             print(path)

#         raise FileNotFoundError(
#             "Some required images are missing."
#         )

#     print("Image check: OK")

#     # --------------------------------------------------------
#     # Resume support
#     # --------------------------------------------------------

#     completed_rows = load_completed_rows(
#         output_path
#     )

#     print(
#         f"Already completed:  "
#         f"{len(completed_rows)}"
#     )

#     # --------------------------------------------------------
#     # GPU information
#     # --------------------------------------------------------

#     if not torch.cuda.is_available():
#         raise RuntimeError(
#             "CUDA is unavailable. "
#             "Run B0 inside a GPU SLURM job."
#         )

#     gpu_name = torch.cuda.get_device_name(0)

#     gpu_memory = (
#         torch.cuda.get_device_properties(0)
#         .total_memory
#         / (1024 ** 3)
#     )

#     print()

#     print(
#         f"GPU:                {gpu_name}"
#     )

#     print(
#         f"GPU memory:         "
#         f"{gpu_memory:.1f} GB"
#     )

#     # --------------------------------------------------------
#     # Load processor and model
#     # --------------------------------------------------------

#     print("\nLoading processor...")

#     processor = AutoProcessor.from_pretrained(
#         model_path,
#         local_files_only=True,
#     )

#     print("Loading model...")

#     model = (
#         AutoModelForMultimodalLM
#         .from_pretrained(
#             model_path,
#             dtype="auto",
#             device_map="auto",
#             local_files_only=True,
#         )
#     )

#     model.eval()

#     print("Model loaded successfully.")

#     # --------------------------------------------------------
#     # Fixed answer-format instruction
#     # --------------------------------------------------------

#     answer_instruction = (
#         "Answer the question directly and concisely using the image "
#         "and your own knowledge. "
#         "If the answer is not directly visible in the image, use your "
#         "general knowledge to give your best answer. "
#         "Give only the answer, preferably as a short phrase or one sentence. "
#         "Do not provide explanations, reasoning, headings, or markdown."
#     )

#     # --------------------------------------------------------
#     # Inference
#     # --------------------------------------------------------

#     total = len(df)
#     processed_this_run = 0

#     with open(
#         output_path,
#         "a",
#         encoding="utf-8",
#     ) as output_file:

#         for position, (_, row) in enumerate(
#             df.iterrows(),
#             start=1,
#         ):

#             row_index = int(
#                 row["row_index"]
#             )

#             if row_index in completed_rows:
#                 continue

#             image_id = str(
#                 row["dataset_image_ids"]
#             )

#             dataset_name = str(
#                 row["dataset_name"]
#             )

#             question = str(
#                 row["question"]
#             )

#             gold_answer = str(
#                 row["answer"]
#             )

#             image_path = get_image_path(
#                 dataset_name,
#                 image_id,
#                 inaturalist_dir,
#                 landmarks_dir,
#             )

#             try:

#                 image = Image.open(
#                     image_path
#                 ).convert("RGB")

#                 # ====================================================
#                 # B0 INPUT
#                 #
#                 # IMAGE
#                 # +
#                 # QUESTION
#                 # +
#                 # GENERIC OUTPUT-FORMAT INSTRUCTION
#                 #
#                 # NO RETRIEVAL
#                 # NO WIKIPEDIA
#                 # NO GOLD EVIDENCE
#                 # NO ARTICLE TITLE
#                 # NO CATEGORY INFORMATION
#                 # ====================================================

#                 prompt_text = (
#                     f"{answer_instruction}\n\n"
#                     f"Question: {question}"
#                 )

#                 messages = [
#                     {
#                         "role": "user",
#                         "content": [
#                             {
#                                 "type": "image",
#                                 "image": image,
#                             },
#                             {
#                                 "type": "text",
#                                 "text": prompt_text,
#                             },
#                         ],
#                     }
#                 ]

#                 inputs = (
#                     processor.apply_chat_template(
#                         messages,
#                         add_generation_prompt=True,
#                         tokenize=True,
#                         return_dict=True,
#                         return_tensors="pt",
#                     )
#                 )

#                 inputs = inputs.to(
#                     model.device
#                 )

#                 with torch.inference_mode():

#                     generated_ids = model.generate(
#                         **inputs,
#                         max_new_tokens=(
#                             args.max_new_tokens
#                         ),
#                         do_sample=False,
#                     )

#                 input_length = (
#                     inputs["input_ids"]
#                     .shape[-1]
#                 )

#                 generated_only = (
#                     generated_ids[
#                         :,
#                         input_length:
#                     ]
#                 )

#                 prediction = (
#                     processor.decode(
#                         generated_only[0],
#                         skip_special_tokens=True,
#                     )
#                     .strip()
#                 )

#                 record = {
#                     "row_index": row_index,
#                     "dataset_name": dataset_name,
#                     "dataset_image_id": image_id,
#                     "image_path": str(image_path),
#                     "question": question,
#                     "gold_answer": gold_answer,
#                     "prediction": prediction,
#                 }

#                 output_file.write(
#                     json.dumps(
#                         record,
#                         ensure_ascii=False,
#                     )
#                     + "\n"
#                 )

#                 # Write each prediction immediately so
#                 # interrupted jobs can resume.
#                 output_file.flush()

#                 processed_this_run += 1

#                 print(
#                     f"[{position}/{total}] "
#                     f"{dataset_name} | "
#                     f"{image_id}"
#                 )

#                 print(
#                     f"Q: {question}"
#                 )

#                 print(
#                     f"A: {prediction}"
#                 )

#                 print("-" * 70)

#             except Exception as error:

#                 print()

#                 print("=" * 70)
#                 print("ERROR")
#                 print("=" * 70)

#                 print(
#                     f"Row:      {row_index}"
#                 )

#                 print(
#                     f"Dataset:  {dataset_name}"
#                 )

#                 print(
#                     f"Image:    {image_path}"
#                 )

#                 print(
#                     f"Question: {question}"
#                 )

#                 print(
#                     f"Error:    {error}"
#                 )

#                 raise

#     # --------------------------------------------------------
#     # Summary
#     # --------------------------------------------------------

#     print()

#     print("=" * 70)
#     print("B0 COMPLETE")
#     print("=" * 70)

#     print(
#         f"Questions selected: "
#         f"{total}"
#     )

#     print(
#         f"Already completed:  "
#         f"{len(completed_rows)}"
#     )

#     print(
#         f"Processed this run: "
#         f"{processed_this_run}"
#     )

#     print(
#         f"Output: "
#         f"{output_path}"
#     )

#     print("=" * 70)


# if __name__ == "__main__":
#     main()

import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM


# ============================================================
# Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run B0 No-Retrieval inference for Encyclopedic-VQA."
    )

    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Local path to the Qwen3-VL model.",
    )

    parser.add_argument(
        "--test-csv",
        type=str,
        default="data/encyclopedic_vqa/b0_available_test.csv",
        help="CSV containing questions to evaluate.",
    )

    parser.add_argument(
        "--inaturalist-dir",
        type=str,
        default="data/encyclopedic_vqa/images/inaturalist",
        help="Directory containing iNaturalist images.",
    )

    parser.add_argument(
        "--landmarks-dir",
        type=str,
        default="data/encyclopedic_vqa/images/landmarks",
        help="Directory containing landmark images.",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSONL file.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum generated answer length.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows for testing.",
    )

    return parser.parse_args()


# ============================================================
# Image path
# ============================================================

def get_image_path(
    dataset_name,
    image_id,
    inaturalist_dir,
    landmarks_dir,
):
    if dataset_name == "inaturalist":
        return inaturalist_dir / f"{image_id}.jpg"

    if dataset_name == "landmarks":
        return landmarks_dir / f"{image_id}.jpg"

    raise ValueError(
        f"Unknown dataset_name: {dataset_name}"
    )


# ============================================================
# Resume support
# ============================================================

def load_completed_rows(output_path):
    completed = set()

    if not output_path.exists():
        return completed

    with open(
        output_path,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

                completed.add(
                    int(record["row_index"])
                )

            except Exception:
                continue

    return completed


# ============================================================
# GPU cleanup
# ============================================================

def clear_gpu_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    model_path = Path(args.model_path)
    test_csv = Path(args.test_csv)

    inaturalist_dir = Path(
        args.inaturalist_dir
    )

    landmarks_dir = Path(
        args.landmarks_dir
    )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("B0 — NO RETRIEVAL")
    print("=" * 70)

    print(
        f"Model:             {model_path}"
    )

    print(
        f"Evaluation CSV:    {test_csv}"
    )

    print(
        f"iNaturalist dir:   {inaturalist_dir}"
    )

    print(
        f"Landmarks dir:     {landmarks_dir}"
    )

    print(
        f"Output:            {output_path}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    df = pd.read_csv(
        test_csv,
        dtype={
            "dataset_image_ids": str,
        },
    )

    df["row_index"] = df.index

    if args.limit is not None:
        df = df.head(
            args.limit
        )

    print()

    print(
        f"Questions selected: {len(df)}"
    )

    print(
        f"Unique images:      "
        f"{df['dataset_image_ids'].nunique()}"
    )

    print(
        f"iNaturalist rows:   "
        f"{(df['dataset_name'] == 'inaturalist').sum()}"
    )

    print(
        f"Landmark rows:      "
        f"{(df['dataset_name'] == 'landmarks').sum()}"
    )

    # --------------------------------------------------------
    # Verify images
    # --------------------------------------------------------

    print("\nChecking images...")

    missing_images = []

    for _, row in df.iterrows():

        image_id = str(
            row["dataset_image_ids"]
        )

        dataset_name = str(
            row["dataset_name"]
        )

        image_path = get_image_path(
            dataset_name,
            image_id,
            inaturalist_dir,
            landmarks_dir,
        )

        if (
            not image_path.exists()
            or image_path.stat().st_size == 0
        ):
            missing_images.append(
                str(image_path)
            )

    if missing_images:

        print(
            f"\nERROR: {len(missing_images)} "
            f"question rows have missing images."
        )

        for path in missing_images[:20]:
            print(path)

        raise FileNotFoundError(
            "Some required images are missing."
        )

    print("Image check: OK")

    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    completed_rows = load_completed_rows(
        output_path
    )

    print(
        f"Already completed:  "
        f"{len(completed_rows)}"
    )

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable. "
            "Run B0 inside a GPU SLURM job."
        )

    gpu_name = (
        torch.cuda.get_device_name(0)
    )

    gpu_memory = (
        torch.cuda
        .get_device_properties(0)
        .total_memory
        / (1024 ** 3)
    )

    print()

    print(
        f"GPU:                {gpu_name}"
    )

    print(
        f"GPU memory:         "
        f"{gpu_memory:.1f} GB"
    )

    # --------------------------------------------------------
    # Processor
    # --------------------------------------------------------

    print(
        "\nLoading processor..."
    )

    processor = (
        AutoProcessor
        .from_pretrained(
            model_path,
            local_files_only=True,
        )
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "Loading model..."
    )

    model = (
        AutoModelForMultimodalLM
        .from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto",
            local_files_only=True,
        )
    )

    model.eval()

    print(
        "Model loaded successfully."
    )

    # --------------------------------------------------------
    # Prompt
    # --------------------------------------------------------

    answer_instruction = (
        "Answer the question directly and concisely using the image "
        "and your own knowledge. "
        "If the answer is not directly visible in the image, use your "
        "general knowledge to give your best answer. "
        "Give only the answer, preferably as a short phrase or one sentence. "
        "Do not provide explanations, reasoning, headings, or markdown."
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    total = len(df)

    processed_this_run = 0

    with open(
        output_path,
        "a",
        encoding="utf-8",
    ) as output_file:

        for position, (_, row) in enumerate(
            df.iterrows(),
            start=1,
        ):

            row_index = int(
                row["row_index"]
            )

            if row_index in completed_rows:
                continue

            # Clear unused memory before starting
            # the next question.
            clear_gpu_memory()

            image_id = str(
                row["dataset_image_ids"]
            )

            dataset_name = str(
                row["dataset_name"]
            )

            question = str(
                row["question"]
            )

            gold_answer = str(
                row["answer"]
            )

            image_path = get_image_path(
                dataset_name,
                image_id,
                inaturalist_dir,
                landmarks_dir,
            )

            image = None
            inputs = None
            generated_ids = None
            generated_only = None

            try:

                with Image.open(
                    image_path
                ) as img:

                    image = img.convert(
                        "RGB"
                    )

                prompt_text = (
                    f"{answer_instruction}\n\n"
                    f"Question: {question}"
                )

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": image,
                            },
                            {
                                "type": "text",
                                "text": prompt_text,
                            },
                        ],
                    }
                ]

                inputs = (
                    processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                )

                inputs = inputs.to(
                    model.device
                )

                with torch.inference_mode():

                    generated_ids = (
                        model.generate(
                            **inputs,
                            max_new_tokens=(
                                args.max_new_tokens
                            ),
                            do_sample=False,
                        )
                    )

                input_length = (
                    inputs["input_ids"]
                    .shape[-1]
                )

                generated_only = (
                    generated_ids[
                        :,
                        input_length:
                    ]
                )

                prediction = (
                    processor.decode(
                        generated_only[0],
                        skip_special_tokens=True,
                    )
                    .strip()
                )

                record = {
                    "row_index": row_index,
                    "dataset_name": (
                        dataset_name
                    ),
                    "dataset_image_id": (
                        image_id
                    ),
                    "image_path": (
                        str(image_path)
                    ),
                    "question": (
                        question
                    ),
                    "gold_answer": (
                        gold_answer
                    ),
                    "prediction": (
                        prediction
                    ),
                }

                output_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                output_file.flush()

                processed_this_run += 1

                print(
                    f"[{position}/{total}] "
                    f"{dataset_name} | "
                    f"{image_id}",
                    flush=True,
                )

                print(
                    f"Q: {question}",
                    flush=True,
                )

                print(
                    f"A: {prediction}",
                    flush=True,
                )

                print(
                    "-" * 70,
                    flush=True,
                )

            except torch.OutOfMemoryError:

                print()
                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    "CUDA OUT OF MEMORY",
                    flush=True,
                )

                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    f"Row:      {row_index}",
                    flush=True,
                )

                print(
                    f"Position: {position}/{total}",
                    flush=True,
                )

                print(
                    f"Dataset:  {dataset_name}",
                    flush=True,
                )

                print(
                    f"Image:    {image_path}",
                    flush=True,
                )

                print(
                    f"Image ID: {image_id}",
                    flush=True,
                )

                print(
                    f"Question: {question}",
                    flush=True,
                )

                raise

            except Exception as error:

                print()
                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    "ERROR",
                    flush=True,
                )

                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    f"Row:      {row_index}",
                    flush=True,
                )

                print(
                    f"Position: {position}/{total}",
                    flush=True,
                )

                print(
                    f"Dataset:  {dataset_name}",
                    flush=True,
                )

                print(
                    f"Image:    {image_path}",
                    flush=True,
                )

                print(
                    f"Question: {question}",
                    flush=True,
                )

                print(
                    f"Error:    {error}",
                    flush=True,
                )

                raise

            finally:

                # Explicitly remove GPU tensors before
                # starting the next question.
                if generated_only is not None:
                    del generated_only

                if generated_ids is not None:
                    del generated_ids

                if inputs is not None:
                    del inputs

                if image is not None:
                    del image

                clear_gpu_memory()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()

    print("=" * 70)
    print("B0 COMPLETE")
    print("=" * 70)

    print(
        f"Questions selected: "
        f"{total}"
    )

    print(
        f"Already completed:  "
        f"{len(completed_rows)}"
    )

    print(
        f"Processed this run: "
        f"{processed_this_run}"
    )

    print(
        f"Output: "
        f"{output_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()