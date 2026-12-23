# U.S. event classification data

Run these modules from the repository root. Use the project's HTTPX dependency and PyArrow (tested with 26.0.1) for Parquet. All data files stay under the ignored `data/` directory.

## Run order

Use the Phoenix Python environment with FastEmbed, NumPy, HTTPX and PyArrow. Initial source collection needs network access. Wikinews categories can change between snapshots. The split step requires the BAAI/bge-small-en-v1.5 model in the local FastEmbed cache and runs offline.

```sh
python -m training.sources
python -m training.us_news
python -m training.finheadlines
python -m training.weak_labels
python -m training.quality
python -m training.split
```

## Synthetic training candidates

`python -m training.finheadlines` verifies the pinned 500,000-row Parquet file, downloading it only when absent. It writes 10,000 unlabeled candidates to `data/processed/synthetic_us_candidates_10000.jsonl`. Use this file alone. The original 2,300-row pilot is a subset. Running with `--size 2300` reproduces the original filename, and other sizes get separate files. The command checks exact normalized titles against the two local real-data review files when available.

Keep labels and splits in separate files keyed by ID. Scale above 10,000 only if independent validation supports it. Review rare categories and group related stories before splitting. Keep the test set out of selection decisions.

Source credit goes to Dhruv Desai and Lavinia Ghita, [FinHeadlineMix](https://huggingface.co/datasets/nvidia/FinHeadlineMix/tree/6bd6a9e004ccd28391654b6ac6df9f64b4a29882), NVIDIA (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Phoenix selects and reorders a subset, retains original headline text, and adds metadata. Preserve this credit and the changes in any downstream dataset or model card.

The script filters by U.S. market terms and company names. It collapses repeated templates that vary only by case, whitespace or numbers, then draws from keyword groups in rotation using seed 42. This can miss relevant stories, include incidental mentions and suppress distinct events. The sample does not represent real market frequencies.

All headlines are fictional. Never serve them as news, citations or market evidence. Provide only the headline to the classifier. The sampling cue is a selection aid and must stay out of the labeling prompt and model inputs. Story grouping and independent labels are still required.

## Real headline review

`python -m training.us_news` intersects one page each from English Wikinews' United States and Economy and business categories. The output is `data/processed/us_business_review.jsonl`. Category membership timestamps describe when pages were added. Date categories support provisional dates only. Check the [source policy](https://en.wikinews.org/wiki/Wikinews:Copyright), individual attribution, publication dates and financial relevance before using any item. Keep human evaluation independent of automated predictions.

## Offline checks

Run `python -m training.weak_labels` from the project root to write provisional labels and abstentions under `data/processed/rules_v1/`. Each prediction uses only the headline. Separate rules that agree on a category count once. Multiple categories, uncertainty markers and unmatched headlines trigger abstention.

First review `data/review/audit_v1.csv` without opening the predictions. Enter one category in the decision column for each of the 100 randomly sampled headlines. Rerun the module for agreement with your decisions. Exclusions count as incorrect, blanks and review flags are skipped. Partial results can be biased. This audit assesses provisional labels only. Rare categories need separate review. The unresolved headlines are in `data/review/abstentions_v1.csv`. Files are joined by ID, and existing worksheets are preserved.

Run `python -m training.labels` to create or validate the private offline worksheet `data/review/synthetic_10000.csv`. Edit only the decision column. Use a name from `LABELS` in `training/labels.py`, `review` for ambiguity, `exclude` for unsuitable items, or leave it blank. The worksheet contains synthetic candidates only. Rerunning the command preserves decisions and checks IDs, text and label names.

```sh
python -m unittest discover -s tests -p check_collection.py
python -m unittest discover -s tests -p check_training_sources.py
python -m unittest discover -s tests -p check_weak_labels.py
python -m unittest discover -s tests -p check_quality.py
python -m unittest discover -s tests -p check_split.py
```

## Quality review

Run python -m training.quality after the first audit files exist. The command scans the cached corpus for up to 200 additional candidates per rare category and rechecks context. Use only rules_v2/screened.jsonl and rules_v2/review_queue.jsonl as the final partition. Other outputs are intermediate. Keep the 306 targeted additions separate when comparing coverage on the original 10,000. The fresh data/review/audit_v2.csv excludes prior audit and rare review IDs. Enter decisions there and rerun for agreement on reviewed items. The rare_v2.csv sample includes pre-screening predictions and should be examined separately. Neither sample is a held-out real-world evaluation.

## Provisional splits

The split step groups normalized duplicates and connects synthetic headlines with BGE cosine similarity at least 0.90, including transitive links. This conservative threshold is a heuristic. Large groups can combine separate events, and related headlines below the threshold can still cross splits. The largest observed group has 210 records.

The seeded allocation considers larger groups first, targets 10% per class and limits a single group's contribution to one fifth of each validation target, rounded down with a minimum of one. Groups that informed rule refinement stay in training. This prioritizes class coverage and can favor repeated templates in validation.

Use only headline text as input and label_id as the provisional target in data/splits/train.jsonl and validation.jsonl. The manifest stores label order, counts, maximum cross-split similarity and optional inverse-frequency weights calculated from training counts alone. Very large weights can amplify weak-label errors. Validation measures agreement with the rules, not real-world accuracy.

The private data/review/real_evaluation.csv contains unapproved candidates. Verify rights and relevance first, then annotate the primary event and story ID independently. Keep each story together when reserving real development and test sets. No final test set is exported.
