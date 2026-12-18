# FDA drug-label QA benchmark: data-creation pipeline

Builds question / context / answer (QCA) items with passage citations from FDA
Structured Product Labeling (SPL) documents on DailyMed.

Pipeline: select labels - download SPL XML - parse to JSONL - generate questions -
merge + add `||PASSAGE_NNNN||` markers - filter (rules, topic, LLM judge, question quality) - final set.

## Setup

Run every command from this directory.

```bash
conda env create -f environment.yml          # or: pip install -r requirements.txt
conda activate fda-data-pipeline
export PYTHONPATH=$PWD/src                   # filter scripts import llm_client and evaluate.*
```
LLM calls go through `src/llm_client.py`, which uses the first key it finds:

| Env var | Provider | Model variable (default) |
|---|---|---|
| `ANTHROPIC_API_KEY` | Anthropic | `CLAUDE_MODEL` (`claude-opus-4-6`) |
| `AZURE_OPENAI_API_KEY` (+ `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION`) | Azure OpenAI | `AZURE_OPENAI_DEPLOYMENT` (`gpt-4o-mini`) |
| `OPENAI_API_KEY` | OpenAI | `OPENAI_MODEL` (`gpt-4o-mini`) |

Exception: Stage 4 (`src/evaluate/eval_question_quality.py`) always calls OpenAI
`gpt-4o-mini`, so `OPENAI_API_KEY` must be set for that step.

Paper setup: all questions in the released benchmark were generated and filtered with OpenAI gpt-4o-mini. To reproduce, set only OPENAI_API_KEY (unset ANTHROPIC_API_KEY and the Azure variables).

The examples below build the **test** split in `data/test`. Repeat with `train` / `dev`
for the other splits. Every step except 3 and 5a–5b runs without an API key.

---

## 1. Select labels and make splits

`data/` holds two FDALabel exports (`fdalabel-query-872013.csv`: all labels;
`fdalabel-query-872014-nda.csv`: NDA only). To refresh them, export a new query
from https://nctr-crs.fda.gov/fdalabel/ with columns that include `SET ID`,
`Generic/Proper Name(s)`, `SPL Effective Date (Month/Day/Year)` and `Marketing Category`.

```bash
python src/make_splits.py --meta data/fdalabel-query-872014-nda.csv --out work \
    --group_by generic --category NDA --ratios 0.7 0.1 0.2 --seed 42
```

Splits are grouped by generic name, so one drug never appears in two splits.
Writes `work/splits/{train,dev,test}.csv`, `*_setids.txt` (newest label per drug) and
`*_candidates.tsv` (all candidate setids per drug, newest first).

## 2. Download and parse labels

```bash
bash realize_splits.sh work/splits/test_candidates.tsv data/test --require-highlights
```

For each drug, this tries candidate setids until one works. For each setid it runs
`run_pipeline_auto.sh --setid <UUID> --outdir data/test`, which:
1. downloads the SPL ZIP from DailyMed and extracts the XML (`src/fetch_spl.py`);
2. parses the XML (`src/parse_xml.py`) into
   - `full.jsonl`: one chunk per record (`drug_name`, `set_id`, `section_title`,
     `section_label`, `section_code`, `chunk_index`, `text`);
   - `highlights.jsonl`: Highlights of Prescribing Information, if the label has them;
3. moves both into `data/test/<drug_id>/`, with the XML in `raw/` and a `MANIFEST.json` of line counts.

The final setids used are written to `data/test/test_final_setids.txt`. Per-setid logs
are written to `data/test/realize_logs/`.

`run_batch_auto.sh` does the same with more options (`--take-per-key N`,
`--allow-no-highlights-fallback`, `--prefer-nda --meta <csv>`).

Alternatives without splits:
- `bash run_pipeline_auto.sh --setid <UUID> --outdir data/test` processes one label.
- `python run_loop.py` processes every setid in both CSVs into `data/`, with 20 parallel workers.
- `python quick_script.py` writes `all_setids.txt`; then `bash download.sh all_setids.txt data/raw` downloads the XML only.

`drug_id` is derived from the drug name, so two setids with the same name share a
folder, and the later one overwrites the earlier.

## 3. Generate questions (LLM)

```bash
bash run_inst.sh <drug_id> data/test      # one drug
python run_generate.py data/test          # every drug folder in data/test, 40 parallel workers
```

`run_inst.sh` writes these into `data/test/<drug_id>/`:

| Script | Output | Method |
|---|---|---|
| `src/build_full_label.py` | `label.txt` | plain concatenated label (reference only) |
| `src/generate_triplets_self_instruct.py --per_chunk 1 --max_tokens 700` | `sections_selfinst.qca.jsonl` | LLM, one factual Q/A per chunk (skips storage, packaging, etc.) |
| `src/generate_triplets_multihop.py --auto_pairs --num_random_pairs 10 --per_pair 1 --max_tokens 700` | `multihop_selfinst.qca.jsonl` | LLM, Q/A that needs two sections (`src/section_pairs.py`) |
| `src/generate_triplets_refusal.py --n 10 --paraphrase 3` | `refusal_selfinst.qca.jsonl` | templates using terms absent from the label, then LLM paraphrases; answer `"Information not found!"` |
| `src/generate_triplets.py --template_file assets/question_templates.json --max_questions_per_section 2` | `highlights.qca.jsonl` | templates over Highlights, no LLM |

Each record has `task` (`factual` / `multihop` / `refusal`), `source`
(`section_selfinst` / `highlights`), `set_id`, `drug_name`, `question`, `answer`,
`citations` and `context`. Change the counts by editing `run_inst.sh`.

## 4. Merge, index, and add passage markers

```bash
bash src/dataset/build_docqa_pipeline.sh data/test
```

Outputs are written next to the split dir (in `data/`):

| Step | Script | Output |
|---|---|---|
| 1 | `merge_triplets.py` | `data/test_docqa.jsonl` + `data/MANIFEST_test_docqa.json` (all 4 QCA files, deduped) |
| 2 | `add_doc_chunk_index.py` | `data/test/<drug_id>/full_idx.jsonl` (adds `doc_chunk_index`, `section_chunk_index`) |
| 3 | `build_full_label_marked.py` | `data/test/<drug_id>/label_marked.txt` (`||PASSAGE_NNNN||` before each chunk) |
| 4 | `aggregate_labels_marked.py` | **`data/full_marked_test_labels.jsonl`**: one marked label per drug (`drug_name`, `set_id`, `drug_id`, `label`) |
| 5 | `align_qca_to_full_idx.py` | `data/test_docqa_indexed.jsonl` (context entries get `doc_chunk_index`) |
| 6 | `enrich_qca_highlights.py` | **`data/test_docqa_indexed_highlights.jsonl`** (highlights context rebuilt from citations; `has_answer` flags) |

Optional: `src/dataset/build_full_labels_with_chunks.py --in_labels data/full_marked_test_labels.jsonl --out_labels <out>`
converts marked labels back into chunk lists.

## 5. Filtering

Every item gets a `qid`: a 16-character SHA1 of set_id, drug_name, source, task,
question and answer (`src/evaluate/qid_utils.py`). The qid links items across all filter stages.

```bash
W=data/filter_test; mkdir -p $W

# 5.0  stamp qids
python src/evaluate/stamp_qids.py \
  --in_jsonl  data/test_docqa_indexed_highlights.jsonl \
  --out_jsonl $W/test_qid.qca.jsonl

# 5a  Stages 1-3: rules -> topic filter (LLM) -> answer judge (LLM)
python src/evaluate/eval_sample_switch.py \
  --in_qca $W/test_qid.qca.jsonl \
  --labels_jsonl data/full_marked_test_labels.jsonl \
  --out_filter_summary $W/filter_summary.jsonl \
  --out_kept_qids $W/kept_qids.txt
#     add --resume to continue an interrupted run (outputs are append-only)

# 5b  Stage 4: question quality (OpenAI gpt-4o-mini), one run per task
for m in factual multihop; do
  python src/evaluate/eval_question_quality.py --mode $m \
    --in_qca $W/test_qid.qca.jsonl \
    --in_kept_qids $W/kept_qids.txt \
    --out_qquality_summary $W/question_quality_$m.jsonl \
    --out_qquality_kept_qids $W/kept_after_question_quality_$m.txt
done

# 5c  drop items with no citable passage
python src/dataset/filter_qca_for_eval.py \
  --in  $W/test_qid.qca.jsonl \
  --out $W/test_eval.qca.jsonl \
  --require_has_answer_for_highlights

# 5d  combine all stages into the final keep list
python src/evaluate/merge_stage4_into_results.py \
  --qca_results_in  $W/filter_summary.jsonl \
  --factual_stage4  $W/question_quality_factual.jsonl \
  --multihop_stage4 $W/question_quality_multihop.jsonl \
  --qca_data_jsonl  $W/test_eval.qca.jsonl \
  --qca_results_out $W/filter_summary_stage4.jsonl \
  --out_meta_txt    $W/final_qids.txt

# 5e  build the final dataset
python src/dataset/build_from_qid.py \
  --qid_meta_txt $W/final_qids.txt \
  --in_qca_jsonl $W/test_eval.qca.jsonl \
  --out_jsonl    data/FINAL_test.filtered.qca.jsonl
#     optional subsampling: --n_highlights N --n_factual N --n_multihop N --n_refusal N --seed 17
```

What each stage does:
- **Stage 1, rules** (`src/evaluate/rule_filters.py`): checks question and answer
  length, that the question names the drug, that it isn't two questions joined
  together (multihop), that the answer overlaps the context (both sections for
  multihop), and that refusal answers are empty or `"Information not found!"`.
- **Stage 2, topic** (`src/evaluate/eval_question_prompts.py`): the LLM assigns one of 9
  label topics (Indications, Dosage & Administration, Dosage Forms, Contraindications,
  Safety, Adverse Events, Drug Interactions, Specific Populations, Pharmacokinetics)
  or "None / Irrelevant"; irrelevant questions are dropped.
- **Stage 3, judge** (`src/evaluate/eval_prompts.py`): factual and multihop answers
  must be supported by the context. For refusals, the judge checks the full marked
  label to confirm the answer really is absent.
- **Highlights** questions skip Stages 1-4 and are kept.
- **Stage 4, question quality** (`src/evaluate/eval_question_quality_prompts.py`):
  rejects answer leakage, mismatch with the context, unanswerable and low-utility
  questions (factual and multihop only).
- **Final keep** (5d): highlights are kept. Factual and multihop items must pass
  the judge and Stage 4 (`quality == "good"`). Refusals must pass the judge. All
  items must also survive 5c.

`data/FINAL_test.filtered.qca.jsonl` (plus `data/full_marked_test_labels.jsonl` for
the label text shown to models) is the benchmark. Each record has `qid`, `task`,
`source`, `set_id`, `drug_name`, `question`, `answer`, `citations`, `references`,
`context` (with `doc_chunk_index` - `PASSAGE_NNNN`), `question_type`,
`qfilter_category` and `qfilter_relevance`.
