import argparse
from pathlib import Path
from collections import Counter
import pandas as pd
import ijson

DATASETS = {
    "encyclopedic_vqa": {
        "kb": Path("data/encyclopedic_vqa/encyclopedic_kb_wiki.json"),
        "test": Path("data/encyclopedic_vqa/test.csv")
    },
    "infoseek": {
        "kb": Path("data/infoseek/infoseek_100k_wiki.json"),
        "test": Path("data/infoseek/test.csv")
    }
}

def section_length_bucket(length):
    if length <= 50:
        return "1-50"
    if length <= 100:
        return "51-100"
    if length <= 200:
        return "101-200"
    if length <= 500:
        return "201-500"
    if length <= 1000:
        return "501-1000"
    return "1000+"

def print_sample(url, article):
    print("\n" + "-" * 70)
    print("SAMPLE ARTICLE")
    print("-" * 70)
    print("URL:", url)
    print("Available fields:", list(article.keys()))

    for field, value in article.items():
        if isinstance(value, list):
            print(f"{field}: {len(value)} entries")
        else:
            print(f"{field}: {str(value)[:200]}")

    sections = article.get("section_texts", [])
    titles = article.get("section_titles", [])

    print("\nSECTION DETAILS")

    for i, text in enumerate(sections):
        title = titles[i] if i < len(titles) else "[Unavailable]"
        text = text if isinstance(text, str) else ""

        print(f"\nSection index: {i}")
        print(f"Title: {title}")
        print(f"Word count: {len(text.split())}")
        print(f"Preview: {text[:250]}")

def inspect_dataset(name, config, limit=None):
    print("\n" + "=" * 70)
    print(f"KNOWLEDGE BASE: {name}")
    print("=" * 70)

    kb_path = config["kb"]
    test_path = config["test"]

    print("File:", kb_path)
    print(f"Size: {kb_path.stat().st_size / 1024**3:.2f} GiB")

    test = pd.read_csv(test_path)
    gold_urls = set(
        test["wikipedia_url"].dropna().astype(str)
    )

    matched_urls = set()
    field_counts = Counter()
    length_distribution = Counter()

    article_count = 0
    wikipedia_keys = 0
    other_keys = 0
    section_count = 0
    empty_sections = 0
    total_words = 0
    max_section_words = 0
    articles_with_section_titles = 0
    mismatched_title_counts = 0
    image_count = 0
    caption_count = 0
    nonempty_captions = 0
    image_mapping_mismatches = 0

    gold_sample_printed = False

    with kb_path.open("rb") as f:
        for url, article in ijson.kvitems(f, ""):
            article_count += 1
            field_counts.update(article.keys())

            if "wikipedia.org/" in url:
                wikipedia_keys += 1
            else:
                other_keys += 1

            if url in gold_urls:
                matched_urls.add(url)

                if not gold_sample_printed:
                    print("\nEXAMPLE OF A GROUND-TRUTH ARTICLE")
                    print_sample(url, article)
                    gold_sample_printed = True

            if article_count <= 2:
                print_sample(url, article)

            sections = article.get("section_texts", [])
            titles = article.get("section_titles", [])
            images = article.get("image_urls", [])
            captions = article.get(
                "image_reference_descriptions", []
            )
            image_indices = article.get(
                "image_section_indices", []
            )

            section_count += len(sections)

            if "section_titles" in article:
                articles_with_section_titles += 1

                if len(titles) != len(sections):
                    mismatched_title_counts += 1

            for section in sections:
                if not isinstance(section, str) or not section.strip():
                    empty_sections += 1
                    continue

                word_count = len(section.split())
                total_words += word_count

                max_section_words = max(
                    max_section_words, word_count
                )

                length_distribution[
                    section_length_bucket(word_count)
                ] += 1

            image_count += len(images)
            caption_count += len(captions)

            nonempty_captions += sum(
                isinstance(caption, str) and bool(caption.strip())
                for caption in captions
            )

            if len(images) != len(image_indices):
                image_mapping_mismatches += 1

            if article_count % 10000 == 0:
                print(
                    f"Processed {article_count:,} articles | "
                    f"Sections: {section_count:,}",
                    flush=True
                )

            if limit is not None and article_count >= limit:
                break

    nonempty_sections = section_count - empty_sections

    print("\n" + "=" * 70)
    print("ARTICLE STATISTICS")
    print("=" * 70)

    if limit is not None:
        print("Inspection mode: SAMPLE ONLY")

    print(f"Articles inspected:          {article_count:,}")
    print(f"Wikipedia URL keys:          {wikipedia_keys:,}")
    print(f"Other URL keys:              {other_keys:,}")

    print("\n" + "=" * 70)
    print("AVAILABLE FIELDS")
    print("=" * 70)

    for field, count in field_counts.most_common():
        print(f"{field:40s} {count:,}")

    print("\n" + "=" * 70)
    print("SECTION STATISTICS")
    print("=" * 70)

    print(f"Total sections:              {section_count:,}")
    print(f"Empty sections:              {empty_sections:,}")
    print(f"Non-empty sections:          {nonempty_sections:,}")
    print(f"Articles with section titles:{articles_with_section_titles:,}")
    print(f"Title count mismatches:      {mismatched_title_counts:,}")
    print(f"Total section words:         {total_words:,}")
    print(f"Longest section:             {max_section_words:,} words")

    if article_count:
        print(
            f"Average sections/article:    "
            f"{section_count / article_count:.2f}"
        )

    if nonempty_sections:
        print(
            f"Average words/section:       "
            f"{total_words / nonempty_sections:.2f}"
        )

    print("\nSECTION LENGTH DISTRIBUTION")

    for bucket in [
        "1-50", "51-100", "101-200",
        "201-500", "501-1000", "1000+"
    ]:
        count = length_distribution[bucket]

        percentage = (
            100 * count / nonempty_sections
            if nonempty_sections else 0
        )

        print(f"{bucket:15s} {count:12,} ({percentage:.2f}%)")

    print("\n" + "=" * 70)
    print("IMAGE STATISTICS")
    print("=" * 70)

    print(f"Image URLs:                  {image_count:,}")
    print(f"Caption entries:             {caption_count:,}")
    print(f"Non-empty captions:          {nonempty_captions:,}")
    print(f"Image mapping mismatches:    {image_mapping_mismatches:,}")

    if limit is None:
        covered_rows = test["wikipedia_url"].isin(matched_urls).sum()
        missing_urls = gold_urls - matched_urls

        print("\n" + "=" * 70)
        print("EXACT GROUND-TRUTH URL COVERAGE")
        print("=" * 70)

        print(f"Total questions:             {len(test):,}")
        print(f"Unique gold URL values:      {len(gold_urls):,}")
        print(f"Matched gold URL values:     {len(matched_urls):,}")
        print(f"Unmatched gold URL values:   {len(missing_urls):,}")
        print(f"Covered question rows:       {covered_rows:,}")

        print(
            f"Exact URL coverage:          "
            f"{100 * covered_rows / len(test):.2f}%"
        )

        print("\nFirst 10 unmatched URL values:")

        for url in sorted(missing_urls)[:10]:
            print(url)

    print("=" * 70)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["encyclopedic_vqa", "infoseek", "all"],
        default="all"
    )

    parser.add_argument(
        "--limit-articles",
        type=int,
        default=None
    )

    args = parser.parse_args()

    datasets = (
        DATASETS.keys()
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset in datasets:
        inspect_dataset(
            dataset,
            DATASETS[dataset],
            args.limit_articles
        )

if __name__ == "__main__":
    main()