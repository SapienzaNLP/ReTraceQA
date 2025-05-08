import json
import csv
from pathlib import Path
from argparse import ArgumentParser

def merge_tsv_jsonl(input_dir, reference_dir, output_dir):
    input_dir = Path(input_dir)
    reference_dir = Path(reference_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for tsv_file in input_dir.glob("*.tsv"):
        base_name = tsv_file.stem
        jsonl_file = reference_dir / f"{base_name}.jsonl"
        output_file = output_dir / f"{base_name}.jsonl"

        if not jsonl_file.exists():
            print(f"Warning: reference file not found for {tsv_file.name}")
            continue

        # Load the TSV annotations
        annotations = []
        with tsv_file.open("r", encoding="utf-8") as tsv_f:
            reader = csv.DictReader(tsv_f, delimiter="\t")
            for row in reader:
                annotations.append({
                    "annotation": row.get("annotation"),
                    "flag": row.get("flag")
                })

        # Merge with the JSONL file
        with jsonl_file.open("r", encoding="utf-8") as ref_f, \
             output_file.open("w", encoding="utf-8") as out_f:
            for i, line in enumerate(ref_f):
                data = json.loads(line)
                if i < len(annotations):
                    data.update(annotations[i])
                else:
                    print(f"Warning: more lines in {jsonl_file.name} than in {tsv_file.name}")
                out_f.write(json.dumps(data) + "\n")

        print(f"Processed {base_name}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert benchmark from tsv to jsonl.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--reference_dir", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output data.")
    args = parser.parse_args()
    merge_tsv_jsonl(**vars(args))