import os
import torch
import getpass
import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download, login
from safetensors.torch import load_file
from f5_tts.model import DiT
from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process

def setup_tts_model(device: str):
    repo_id = "ai4bharat/IndicF5"
    ckpt_path = hf_hub_download(repo_id, filename="model.safetensors")
    vocab_path = hf_hub_download(repo_id, filename="checkpoints/vocab.txt")

    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

    tts_model = load_model(
        DiT,
        dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
        mel_spec_type="vocos",
        vocab_file=vocab_path,
        device=device
    )

    state_dict = load_file(ckpt_path, device=device)
    state_dict = {k.replace("ema_model._orig_mod.", ""): v for k, v in state_dict.items() if "vocoder" not in k}
    tts_model.load_state_dict(state_dict, strict=False)
    tts_model.eval().to(device)

    return tts_model, vocoder

if __name__ == "__main__":
    print("Authentication Required")
    hf_write_token = getpass.getpass("Enter your Hugging Face WRITE Token: ")
    login(token=hf_write_token)
    print("-" * 40)

    prompts_file = "/home1/Anshuman/clean_odia_prompts.txt"
    if not os.path.exists(prompts_file):
        print(f"Error: Could not find {prompts_file}. Please run prepare_prompts.py first.")
        exit(1)

    print("Loading Odia prompts...")
    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(prompts)} valid Odia prompts.")

    golden_metadata_path = "/home1/Anshuman/usefull_spk/metadata.csv"
    df_golden = pd.read_csv(golden_metadata_path)
    ref_row = df_golden.iloc[0]
    
    ref_audio = os.path.join("/home1/Anshuman/usefull_spk", ref_row['audio_file'])
    ref_text = ref_row['text']

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading IndicF5 Model...")
    tts_model, vocoder = setup_tts_model(device)

    output_dir = "/home1/Anshuman/generated_odia_tts"
    os.makedirs(output_dir, exist_ok=True)

    generated_dataset_metadata = []

    print(f"Starting Inference using Reference Speaker {ref_row['speaker_id']}...")
    
    for i, target_text in enumerate(prompts):
        line_number = i + 1
        try:
            audio_out, sample_rate, _ = infer_process(
                ref_audio, ref_text, target_text,
                tts_model, vocoder,
                mel_spec_type="vocos", device=device
            )

            if getattr(audio_out, 'dtype', None) == np.int16:
                audio_out = audio_out.astype(np.float32) / 32768.0

            file_name = f"line_{line_number:04d}.wav"
            file_path = os.path.join(output_dir, file_name)
            
            sf.write(file_path, audio_out, sample_rate)
            generated_dataset_metadata.append({
                "audio_file": file_name,
                "text": target_text,
                "speaker_id": ref_row['speaker_id']
            })

            if line_number % 10 == 0 or line_number == len(prompts):
                print(f"Generated {line_number}/{len(prompts)} files...")

        except Exception as e:
            print(f"Failed on line {line_number} prompt: {target_text[:30]}... Error: {e}")

    metadata_output_path = os.path.join(output_dir, "generated_metadata.csv")
    pd.DataFrame(generated_dataset_metadata).to_csv(metadata_output_path, index=False, encoding='utf-8')
    
    print("-" * 40)
    print(f"Inference complete! Saved {len(generated_dataset_metadata)} audio files.")
    print(f"Dataset mapped and saved to: {metadata_output_path}")