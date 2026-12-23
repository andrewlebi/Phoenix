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

## Prepare DeBERTa batches

Use the separate training environment from the repository root. The verified setup used Python 3.12, torch 2.11.0+cu128, transformers 4.57.6, sentencepiece 0.2.3 and huggingface_hub 0.36.2.

For a fresh checkout with the private splits available, download the pinned public checkpoint once using Python in that environment.

```python
from huggingface_hub import snapshot_download
from training.prepare import CHECKPOINT, REVISION

snapshot_download(
    "microsoft/deberta-v3-base", revision=REVISION, local_dir=CHECKPOINT,
    allow_patterns=["config.json", "tokenizer_config.json", "spm.model", "pytorch_model.bin"],
)
```

Run the offline tests and benchmark.

```powershell
python -m unittest training.test_prepare
python -m training.prepare
```

The script checks IDs, group separation, weak labels and class counts. It measures lengths including special tokens and stops if any exceed 128. It shuffles training rows and preserves validation order. Each batch pads to the next multiple of eight that fits its longest input.

The encoder loads pretrained weights. The pooler and 13-class head start with random weights. The local report in `artifacts/day9/benchmark.json` times ten batches per split after eight warmups. Timing includes collation, device transfer, inference, loss and finite-value checks. It excludes tokenization, training and optimizer updates. Peak memory covers PyTorch allocations only. Predictions have no established accuracy at this stage.

## Train and export locally

Use the same training environment with PEFT 0.18.1 and scikit-learn 1.10.0. Once the base checkpoint and splits are available, run from the repository root in PowerShell.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m unittest training.test_prepare training.test_train
python -m training.train
```

Training requires CUDA. It checks the first optimizer update, then continues through four epochs. The rank-16 query and value adapters, pooler and classifier train with weighted cross entropy. AdamW uses a peak learning rate of 0.0002, 10% linear warmup followed by linear decay and gradient clipping at norm 1. The training loss is weighted and the validation loss is unweighted. Compare each across epochs separately.

Pass the printed run directory to `python -m training.export <run-directory>`. The exporter creates a new classifier directory, loads the best validation macro-F1 checkpoint on CPU and checks each prediction against the saved GPU results. Use a fresh output directory for each export. The inference checkpoints omit optimizer state and require the pinned base. Keep all run artifacts private.

The first run matched 649 of 669 synthetic validation labels (97.01% accuracy, 0.8901 macro-F1). All 669 CPU predictions matched GPU predictions. Only two validation examples represented leadership and insiders. These results measure agreement with labeling rules on a split used for checkpoint selection. Independent human-labeled evaluation remains outstanding.

## Human-labeled development comparison

Before inference, map each annotation to its source ID and freeze a private CSV with unique id, item, headline, decision (integer class), prior_log, license_url and status columns. Retain attribution, source URL, date, story group and exclusions alongside them. Only reviewed rows explicitly marked include are scored. Save the SHA-256 of the exact frozen.csv bytes in frozen.sha256 in the same directory. Never revise that snapshot after viewing predictions.

Run the first command with the Phoenix environment for the screened v2 rules and the second with the training environment for CPU inference. Use a fresh copy of the frozen inputs for a repeat run. Existing results are protected against overwrite.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m training.compare data/review/day9
.venv/training/Scripts/python.exe -m training.compare data/review/day9 --classifier artifacts/day9/deberta-20261223T212837Z/classifier
```

The development sample used original English [Wikinews](https://en.wikinews.org/wiki/Wikinews:Copyright) titles. Retain source links and [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) attribution in the local records. One selected title predates the September 2005 cutoff. The source records remain private.

Of 81 annotations, 15 had unresolved source checks or conflicting records, 27 were outside the U.S. company scope and two were ambiguous. Selection preceded prediction. The remaining 37 headlines covered six reference categories and 32 manually assigned groups. They include related events and older technology coverage. Each headline counts once.

| Slice | Correct | Accuracy | Macro-F1 over represented reference classes | Cohen's kappa |
|---|---:|---:|---:|---:|
| DeBERTa on all selected headlines | 16/37 | 43.24% | 0.387 | 0.343 |
| DeBERTa where rules answered | 8/8 | 100% | 1.000 | 1.000 |
| Screened rules where they answered | 8/8 | 100% | 1.000 | 1.000 |

Rules covered 21.62% of headlines across three categories. DeBERTa matched 8 of the other 29. Neither approach demonstrated superiority on the paired sample. Kappa measures agreement with one annotator. The JSON also reports fixed 13-label macro-F1 with undefined scores set to zero (0.178 for the model across 37). Confusion matrices use reference rows and prediction columns.

The model matched 7/8 legal, 4/6 deals, 4/5 product, 1/13 general news, 0/4 leadership and 0/1 earnings references. Eight predictions were technology breakthroughs with no matching reference. Keep this model experimental. The synthetic and development results differ in source, labels and class mix. Reserve a fresh, independently labeled story-separated test set before claiming generalization.

## Revision after error analysis

General news covers a clear business event outside the specific categories. Examples include operations, recalls, outages, employment policies and usage milestones. A product launch requires a new offering or newly available service. A technology breakthrough requires an explicit technical advance. Leadership covers a change in executive responsibilities or an insider transaction. Only classify the main action. Flag genuinely unclear headlines for review and exclude unrelated material separately.

Run in the training environment with the pinned local checkpoint. Keep the original exports. Use the run paths printed by the training commands.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m training.train --weights sqrt
python -m training.train --weights sqrt --augment
python -m training.export <weights-run>
python -m training.export <augmented-run>
python -m training.confidence data/review/day9 <original-run>/classifier <weights-run>/classifier <augmented-run>/classifier
```

Square roots reduce the relative influence of rare classes. The augmented run also sets aside 17 earnings rows mentioning dividends or payouts and adds 60 assistant-authored fictional examples from training/augment.py. They are training examples only. Weight counts are recomputed over 6,050 rows. The original files and 669 validation examples remain unchanged. Checkpoints were selected by synthetic macro-F1. The development sample informed these changes and has only six reference classes.

| Run | Synthetic macro-F1 | Development matches | Six-class macro-F1 | Kappa | General news recall |
|---|---:|---:|---:|---:|---:|
| Original | 0.890 | 16/37 | 0.387 | 0.343 | 1/13 |
| Square-root weights | 0.871 | 18/37 | 0.451 | 0.397 | 0/13 |
| Square-root weights and revised data | 0.915 | 26/37 | 0.728 | 0.627 | 6/13 |

The last run corrected ten previous disagreements without introducing new ones on this sample. It still missed three of four leadership and seven of thirteen general news references. The sample cannot isolate the effects of filtering and adding examples. Each run used one seed.

The confidence check measures selective accuracy and coverage using maximum softmax score. At 0.80 the last run matched 21 of 23 accepted items, leaving 14 unanswered including five previously correct. The scores are uncalibrated. No production threshold has been selected.

The private reserved_candidates.csv holds 31 historical Wikinews candidates from a separate cached business listing. Source IDs and case-insensitive titles were checked against the current review set, and titles against the training and validation inputs. Before any final evaluation verify usage rights, dates, relevance and related stories, obtain independent human labels, and freeze the selection and decision threshold. Seek wider class and time coverage. Keep these rows away from model selection.
