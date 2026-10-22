import argparse
import json
from pathlib import Path

import pandas as pd

import evaluation_utils


# ============================================================
# Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Encyclopedic-VQA predictions using the "
            "official Exact Match + BEM evaluation."
        )
    )

    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="JSONL file containing model predictions.",
    )

    parser.add_argument(
        "--test-csv",
        type=str,
        required=True,
        help="Evaluation CSV used to generate the predictions.",
    )

    parser.add_argument(
        "--scores-output",
        type=str,
        required=True,
        help="JSONL output containing the score for each example.",
    )

    parser.add_argument(
        "--summary-output",
        type=str,
        required=True,
        help="JSON file containing aggregate metrics.",
    )

    parser.add_argument(
        "--csv-output",
        type=str,
        required=True,
        help="CSV file containing per-example evaluation results.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for testing the evaluator.",
    )

    return parser.parse_args()


# ============================================================
# Load predictions
# ============================================================

def load_predictions(predictions_path):
    predictions = {}

    with open(
        predictions_path,
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            row_index = int(
                record["row_index"]
            )

            if row_index in predictions:
                raise ValueError(
                    f"Duplicate row_index {row_index} "
                    f"in predictions file."
                )

            predictions[row_index] = record

    return predictions


# ============================================================
# Load previously evaluated examples
# ============================================================

def load_existing_scores(scores_path):
    scores = {}

    if not scores_path.exists():
        return scores

    with open(
        scores_path,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            row_index = int(
                record["row_index"]
            )

            scores[row_index] = record

    return scores


# ============================================================
# Reference parsing
# ============================================================

def get_reference_list(answer):
    """
    Encyclopedic-VQA uses:

        |   = multiple reference answers from annotators
        &&  = multiple items inside a multi_answer answer

    We split only on |.

    We intentionally leave && untouched because the official
    evaluator handles multi_answer questions itself.
    """

    answer = str(answer)

    references = [
        reference.strip()
        for reference in answer.split("|")
        if reference.strip()
    ]

    if not references:
        raise ValueError(
            f"No valid references found in answer: {answer}"
        )

    return references


# ============================================================
# Aggregate metrics
# ============================================================

def calculate_group_metrics(df, group_column):
    results = {}

    for group_name, group_df in df.groupby(
        group_column
    ):
        total = len(group_df)

        correct = int(
            group_df["bem_score"].sum()
        )

        accuracy = (
            correct / total
            if total > 0
            else 0.0
        )

        results[str(group_name)] = {
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "accuracy_percent": accuracy * 100.0,
        }

    return results


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    predictions_path = Path(
        args.predictions
    )

    test_csv_path = Path(
        args.test_csv
    )

    scores_output_path = Path(
        args.scores_output
    )

    summary_output_path = Path(
        args.summary_output
    )

    csv_output_path = Path(
        args.csv_output
    )

    scores_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("=" * 70)
    print("ENCYCLOPEDIC-VQA — OFFICIAL BEM EVALUATION")
    print("=" * 70)

    print(
        f"Predictions:      {predictions_path}"
    )

    print(
        f"Evaluation CSV:   {test_csv_path}"
    )

    print(
        f"Scores output:    {scores_output_path}"
    )

    print(
        f"Summary output:   {summary_output_path}"
    )

    print(
        f"CSV output:       {csv_output_path}"
    )

    df = pd.read_csv(
        test_csv_path,
        dtype={
            "dataset_image_ids": str,
        },
    )

    df["row_index"] = df.index

    if args.limit is not None:
        df = df.head(
            args.limit
        ).copy()

    print()
    print(
        f"Examples selected: {len(df)}"
    )

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    predictions = load_predictions(
        predictions_path
    )

    print(
        f"Predictions loaded: {len(predictions)}"
    )

    # --------------------------------------------------------
    # Validate required fields
    # --------------------------------------------------------

    required_columns = {
        "question",
        "question_type",
        "answer",
        "dataset_name",
        "dataset_image_ids",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Evaluation CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    # --------------------------------------------------------
    # Make sure every selected row has a prediction
    # --------------------------------------------------------

    missing_prediction_rows = []

    for row_index in df["row_index"]:

        row_index = int(
            row_index
        )

        if row_index not in predictions:
            missing_prediction_rows.append(
                row_index
            )

    if missing_prediction_rows:

        raise ValueError(
            f"{len(missing_prediction_rows)} "
            "evaluation rows have no prediction. "
            f"First missing rows: "
            f"{missing_prediction_rows[:20]}"
        )

    print(
        "Prediction coverage: OK"
    )

    # --------------------------------------------------------
    # Load resume state
    # --------------------------------------------------------

    completed_scores = (
        load_existing_scores(
            scores_output_path
        )
    )

    print(
        f"Already evaluated: {len(completed_scores)}"
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    total = len(df)

    evaluated_this_run = 0

    with open(
        scores_output_path,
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

            prediction_record = (
                predictions[row_index]
            )

            candidate = str(
                prediction_record["prediction"]
            ).strip()

            question = str(
                row["question"]
            )

            question_type = str(
                row["question_type"]
            )

            dataset_name = str(
                row["dataset_name"]
            )

            image_id = str(
                row["dataset_image_ids"]
            )

            reference_list = (
                get_reference_list(
                    row["answer"]
                )
            )

            # -----------------------------------------------
            # Resume safety check
            # -----------------------------------------------

            if row_index in completed_scores:

                previous = (
                    completed_scores[row_index]
                )

                previous_candidate = str(
                    previous["prediction"]
                )

                if (
                    previous_candidate
                    != candidate
                ):
                    raise ValueError(
                        "Prediction changed for already "
                        f"evaluated row {row_index}."
                    )

                continue

            # -----------------------------------------------
            # Official Encyclopedic-VQA evaluation
            # -----------------------------------------------

            score = (
                evaluation_utils.evaluate_example(
                    question=question,
                    reference_list=reference_list,
                    candidate=candidate,
                    question_type=question_type,
                )
            )

            score = float(
                score
            )

            record = {
                "row_index": row_index,
                "dataset_name": dataset_name,
                "dataset_image_id": image_id,
                "question_type": question_type,
                "question": question,
                "references": reference_list,
                "prediction": candidate,
                "bem_score": score,
            }

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

            output_file.flush()

            evaluated_this_run += 1

            print(
                f"[{position}/{total}] "
                f"{dataset_name} | "
                f"{question_type} | "
                f"score={score:.0f}",
                flush=True,
            )

            print(
                f"Q: {question}",
                flush=True,
            )

            print(
                f"Gold: {reference_list}",
                flush=True,
            )

            print(
                f"Prediction: {candidate}",
                flush=True,
            )

            print(
                "-" * 70,
                flush=True,
            )

    # --------------------------------------------------------
    # Reload complete score file
    # --------------------------------------------------------

    all_scores = (
        load_existing_scores(
            scores_output_path
        )
    )

    selected_row_indices = set(
        int(x)
        for x in df["row_index"]
    )

    selected_scores = [
        record
        for row_index, record
        in all_scores.items()
        if row_index
        in selected_row_indices
    ]

    if (
        len(selected_scores)
        != total
    ):
        raise ValueError(
            "Evaluation finished but the score file "
            "does not contain all selected examples. "
            f"Expected {total}, "
            f"found {len(selected_scores)}."
        )

    # --------------------------------------------------------
    # Create evaluation DataFrame
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        selected_scores
    )

    results_df = (
        results_df
        .sort_values(
            "row_index"
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Overall result
    # --------------------------------------------------------

    overall_total = len(
        results_df
    )

    overall_correct = int(
        results_df[
            "bem_score"
        ].sum()
    )

    overall_accuracy = (
        overall_correct
        / overall_total
    )

    # --------------------------------------------------------
    # Breakdown
    # --------------------------------------------------------

    by_dataset = (
        calculate_group_metrics(
            results_df,
            "dataset_name",
        )
    )

    by_question_type = (
        calculate_group_metrics(
            results_df,
            "question_type",
        )
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {
        "predictions_file": (
            str(predictions_path)
        ),
        "evaluation_csv": (
            str(test_csv_path)
        ),
        "scores_file": (
            str(scores_output_path)
        ),
        "number_of_examples": (
            overall_total
        ),
        "overall": {
            "correct": overall_correct,
            "total": overall_total,
            "accuracy": (
                overall_accuracy
            ),
            "accuracy_percent": (
                overall_accuracy
                * 100.0
            ),
        },
        "by_dataset": (
            by_dataset
        ),
        "by_question_type": (
            by_question_type
        ),
    }

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    with open(
        summary_output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    results_df.to_csv(
        csv_output_path,
        index=False,
    )

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BEM EVALUATION COMPLETE")
    print("=" * 70)

    print()
    print("OVERALL")
    print(
        f"Correct:   "
        f"{overall_correct}/{overall_total}"
    )

    print(
        f"Accuracy:  "
        f"{overall_accuracy * 100:.2f}%"
    )

    print()
    print("BY DATASET")

    for (
        dataset_name,
        metrics
    ) in by_dataset.items():

        print(
            f"{dataset_name:20s} "
            f"{metrics['correct']:4d}/"
            f"{metrics['total']:4d} "
            f"("
            f"{metrics['accuracy_percent']:.2f}%"
            f")"
        )

    print()
    print("BY QUESTION TYPE")

    for (
        question_type,
        metrics
    ) in by_question_type.items():

        print(
            f"{question_type:20s} "
            f"{metrics['correct']:4d}/"
            f"{metrics['total']:4d} "
            f"("
            f"{metrics['accuracy_percent']:.2f}%"
            f")"
        )

    print()
    print(
        f"Evaluated this run: "
        f"{evaluated_this_run}"
    )

    print(
        f"Per-example scores: "
        f"{scores_output_path}"
    )

    print(
        f"Summary:            "
        f"{summary_output_path}"
    )

    print(
        f"Results CSV:        "
        f"{csv_output_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()