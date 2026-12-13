"""
generate a file for manual review of KNOWN/UNKNOWN classification for unique answers in the experimment
"""

import json
import csv

def extract_unique_answers(input_filepaths, output_filepath):
    unique_entries = set()
    total_files_processed = 0

    for filepath in input_filepaths:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict) and "examples" in data:
                items_to_process = data["examples"]
            elif isinstance(data, list):
                items_to_process = data
            else:
                print(f"Skipping {filepath}: Could not find 'examples' list.")
                continue
            
            total_files_processed += 1

            for item in items_to_process:
                if not isinstance(item, dict):
                    continue

                # 1. Check baseline
                baseline = item.get("baseline", {})
                if baseline:
                    ans = baseline.get("answer", "")
                    cat = baseline.get("category", "")
                    unique_entries.add((ans, cat))

                # Check intervention and control responses across all k values.
                by_k = item.get("by_k", {})
                for k_val, k_data in by_k.items():
                    for condition in ["topk_removed", "control_removed"]:
                        cond_data = k_data.get(condition, {})
                        if cond_data:
                            ans = cond_data.get("answer", "")
                            cat = cond_data.get("category", "")
                            unique_entries.add((ans, cat))
                            
        except FileNotFoundError:
            print(f"Error: File not found - {filepath}")
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from - {filepath}")

    headers = [
        "answer_text", 
        "predicted_label", 
        "manual_label" #to write the corrected label
    ]
    
    #alphabetically by answer text 
    sorted_entries = sorted(list(unique_entries), key=lambda x: str(x[0]).lower())

    with open(output_filepath, 'w', newline='', encoding='utf-8',) as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(headers)
        for entry in sorted_entries:
            writer.writerow([entry[0], entry[1], ""])

    print(f"processed {total_files_processed} files.")
    print(f"{len(sorted_entries)} unique answer contexts across all files.")
    print(f"saved to: {output_filepath}")

if __name__ == "__main__":
    INPUT_FILES = [
        "results/hotpot_mistral.json",
        "results/hotpot_qwen.json",
        "results/musique_mistral.json",
        "results/musique_qwen.json"
    ] 
    OUTPUT_FILE = "unique_answers_for_review.csv"
    
    extract_unique_answers(INPUT_FILES, OUTPUT_FILE)

