import os
import re

MAX_PROMPTS = 11
extract_dir = "/home1/Anshuman/odiencorp_raw/OdiEnCorp_2.0"
output_file = "/home1/Anshuman/clean_odia_prompts.txt"

odia_pattern = re.compile(r'[\u0B00-\u0B7F]')
valid_prompts = set()

limit_text = "ALL" if MAX_PROMPTS is None else str(MAX_PROMPTS)
print(f"Extraction Mode: {limit_text} prompts.")
print(f"Searching inside {extract_dir}...")

target_files = ["odiencorp20-train", "odiencorp20-dev", "odiencorp20-test"]
stop_searching = False

for filename in target_files:
    if stop_searching:
        break
        
    file_path = os.path.join(extract_dir, filename)
    if not os.path.exists(file_path):
        continue
        
    print(f"  Scanning: {filename}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                for part in line.split('\t'):
                    part = part.strip()
                    if odia_pattern.search(part) and 20 <= len(part) <= 120:
                        valid_prompts.add(part)
                        
                        if MAX_PROMPTS is not None and len(valid_prompts) >= MAX_PROMPTS:
                            stop_searching = True
                            break
                if stop_searching:
                    break
    except Exception as e:
        print(f"  Skipping {filename} due to read error: {e}")

prompts_list = list(valid_prompts)
print(f"\nSuccess! Found {len(prompts_list)} valid Odia sentences.")

if prompts_list:
    with open(output_file, "w", encoding="utf-8") as f:
        for prompt in prompts_list: 
            f.write(prompt + "\n")
    print(f"Saved {len(prompts_list)} prompts to '{output_file}'.")
    print("You are now ready to run python3 inferance_tts.py!")
else:
    print("Warning: Could not find any Odia text.")