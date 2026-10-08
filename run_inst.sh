drug_id=${1:-""}
datadir=${2:-"fda-data/test"}

python src/build_full_label.py \
    --in $datadir/$drug_id/full.jsonl \
    --out $datadir/$drug_id/label.txt

python src/generate_triplets_self_instruct.py \
    --full $datadir/$drug_id/full.jsonl \
    --out $datadir/$drug_id/sections_selfinst.qca.jsonl \
    --per_chunk 1 \
    --max_tokens 700

python src/generate_triplets_multihop.py \
    --full $datadir/$drug_id/full.jsonl \
    --out $datadir/$drug_id/multihop_selfinst.qca.jsonl \
    --num_random_pairs 10 \
    --auto_pairs \
    --per_pair 1 \
    --max_tokens 700

python src/generate_triplets_refusal.py \
  --full $datadir/$drug_id/full.jsonl \
  --out $datadir/$drug_id/refusal_selfinst.qca.jsonl \
  --n 10 \
  --paraphrase 3

python src/generate_triplets.py \
  --input $datadir/$drug_id/highlights.jsonl \
  --output_jsonl $datadir/$drug_id/highlights.qca.jsonl \
  --template_file assets/question_templates.json \
  --max_questions_per_section 2
