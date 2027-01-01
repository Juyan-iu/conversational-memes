# 03_filter_and_label - Candidate Validation and Labeling

This folder contains the validation, meme-level labeling, cleanup, and refill
pipeline used after candidate meme replies are collected in
[`../01_collection`](../01_collection/README.md).

The public reproducibility workflow keeps the scripts needed to rebuild the
curated candidate pool. Legacy annotation resources from earlier experiments
are intentionally omitted because those labels are not part of the paper's
released task.

**Paper location:** Sec. 3.1 (Annotation); App. D (label schema and prompts), E (annotation validation), F (benchmark construction inputs)

This stage takes the meme-reply candidates retained by the MemeTector filter
(stage `02`/`01`) and produces the labeled MemeConv records used by the
benchmark (`04`), the generation study (`06`), and the analysis (`07`).

For each retained candidate it:

1. Validates whether the candidate image is an internet meme (`gpt-5.4-mini`).
2. Adds a **context-independent visual description** of the meme image.
3. Adds **binary stance labels** (sarcastic / humorous / offensive), assigned
   from the meme reply **together with its conversational context** (original
   post, quoted post, and parent reply).
4. Writes one JSON record per meme reply plus a labeled JSONL.

Stance and visual descriptions are released as **silver labels**; they are not
used in benchmark construction (neither in distractor generation nor in the
answer key). See Appendix E for the human audit of these labels.

## Files

```text
03_filter_and_label/
├── label_filtered_records.py        # Validate + label (stance, visual) filtered records
├── postprocess.py                   # Clean labeled_final (English filter, monthly target)
├── export_public_labeled_release.py # Export paper-facing public labeled release
├── make_annotation_xlsx.py          # Build human-annotation sheets for the label audit (App. E)
├── requirements.txt
├── .env.example                     # OPENAI_API_KEY
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
```

`make_annotation_xlsx.py` additionally renders thread cards with Playwright:

```bash
python -m playwright install chromium
```

## Run

### 1. Validate and label records

```bash
python label_filtered_records.py \
    --input filtered_records \
    --out labeled_records \
    --model gpt-5.4-mini
```

Key options:

| Option | Purpose |
| --- | --- |
| `--input` | Filtered output dir, records dir, JSON, or JSONL. |
| `--out` | Output directory for labeled records. |
| `--model` | Labeling model (default `gpt-5.4-mini`). |
| `--model-visual` | Optional separate model for image validation / visual description. |
| `--validation-threshold` | Meme-validation confidence cutoff (default 0.8). |
| `--uid` | Label only the given UID(s); can repeat. |
| `--keep-invalid` | Keep records that fail validation, with null labels. |
| `--allow-remote-images` | Use CDN image URLs when local images are missing. |

Each record stores only paper-facing fields: `meme_validation`,
`stance_labels`, `visual_description`, and `labeled_at`.

### 2. Post-process into the final dataset

```bash
python postprocess.py                 # inspect current status
python postprocess.py --clean         # apply English-language filter
python postprocess.py --clean --replace  # overwrite the source file
```

### 3. Export the public labeled release

```bash
python export_public_labeled_release.py \
    --input labeled_final/labeled_memes.jsonl \
    --out ../download/data/labeled_release.jsonl
```

By default, internal discourse-function labels are **not** exported.

### 4. (Optional) Build human-annotation sheets

Used to produce the stance / visual-description audit sheets evaluated by the
three independent annotators (Appendix E):

```bash
python make_annotation_xlsx.py \
    --input labeled_final/labeled_memes.jsonl \
    --output annotation_200.xlsx \
    --n 200 --seed 42
```

## Stance labeling prompt

Stance labels are produced with the meme reply **in its conversation context**.
The prompt format is:

```text
Classify the stance of the current meme reply in its conversation context.

Previous Context:
{context}          # [Original Post] / [Quoted Post] / [Parent Reply]

Current Meme Reply Text:
{utterance}

Return ONLY JSON with boolean values for: sarcastic, humorous, offensive.
```

See Appendix D for the full prompt and label definitions.

## Outputs

Labeled records and images are not tracked in git (see `.gitignore`). This
stage feeds `04_benchmark/` (benchmark construction) and `07_analysis/`
(dataset statistics and the label audit).

## Output

```text
labeled_final/
├── labeled_memes.jsonl
├── shortage.json
├── records/
│   └── <uid>.json
└── images/
```

Each accepted record preserves the original stage-01 fields and adds curation
metadata such as:

```json
{
  "uid": "...",
  "meme_validation": {
    "passed": true,
    "valid_ratio": 1.0,
    "validations": []
  },
  "downloaded_images": {
    "meme_reply": []
  },
  "meme_annotation": {
    "stance_labels": {
      "sarcastic": false,
      "humorous": true,
      "offensive": false
    },
    "visual_description": "..."
  },
  "stance_labels": {
    "sarcastic": false,
    "humorous": true,
    "offensive": false
  },
  "visual_description": "...",
  "labeled_at": "2025-..."
}
```

## Notes

- `postprocess.py` uses conservative language filtering: short text, slang, and
  emoji-heavy posts are usually kept, while clear non-English records and
  mass-mention posts are removed.
