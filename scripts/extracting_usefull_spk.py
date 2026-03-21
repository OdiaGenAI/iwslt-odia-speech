import os
import torch
import torchaudio
import numpy as np
import shutil
import random
import pandas as pd
from tqdm import tqdm
from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances

class OpenSLRSpeakerAnalyzer:
    def __init__(self, base_path: str, distance_threshold: float = 0.5):
        self.base_path = base_path
        self.audio_dir = os.path.join(base_path, "audio")
        self.txt_path = os.path.join(base_path, "txt.or")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", 
            run_opts={"device": self.device}
        )
        self.distance_threshold = distance_threshold

    def parse_manifest(self) -> dict:
        manifest = {}
        with open(self.txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    manifest[parts[0]] = parts[1]
        return manifest

    def extract_embedding(self, audio_path: str) -> np.ndarray:
        signal, fs = torchaudio.load(audio_path)
        
        if fs != 16000:
            signal = torchaudio.functional.resample(signal, fs, 16000)
            
        with torch.no_grad():
            embeddings = self.classifier.encode_batch(signal)
            
        return embeddings.squeeze().cpu().numpy()

    def analyze(self) -> tuple[int, dict]:
        manifest = self.parse_manifest()
        embeddings = []
        valid_files = []

        for file_id, transcript in manifest.items():
            audio_path = os.path.join(self.audio_dir, file_id)
            if not audio_path.endswith('.wav'):
                audio_path += '.wav'
            
            if os.path.exists(audio_path):
                try:
                    emb = self.extract_embedding(audio_path)
                    embeddings.append(emb)
                    valid_files.append((file_id, audio_path, transcript))
                except Exception as e:
                    print(f"Failed processing {audio_path}: {e}")

        if not embeddings:
            raise ValueError("No valid audio files found or processed.")

        embeddings_matrix = np.array(embeddings)
        distance_matrix = pairwise_distances(embeddings_matrix, metric="cosine")
        
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=self.distance_threshold
        )
        
        labels = clustering.fit_predict(distance_matrix)
        num_speakers = len(set(labels))
        
        clustered_data = {}
        for i, label in enumerate(labels):
            if label not in clustered_data:
                clustered_data[label] = []
            clustered_data[label].append(valid_files[i])

        return num_speakers, clustered_data

def export_golden_dataset(clusters: dict, output_base_dir: str, min_utterances: int = 500, max_utterances: int = 1200):
    output_audio_dir = os.path.join(output_base_dir, "audio")
    os.makedirs(output_audio_dir, exist_ok=True)
    
    metadata = []
    total_exported = 0
    golden_speakers = 0

    print(f"\nScanning for Golden Tier Speakers (Min: {min_utterances}, Max Cap: {max_utterances})...")
    
    for speaker_id, files in clusters.items():
        num_files = len(files)
        
        if num_files >= min_utterances:
            golden_speakers += 1
            
            if num_files > max_utterances:
                print(f"  Speaker {speaker_id}: Downsampling from {num_files} to {max_utterances}...")
                export_files = random.sample(files, max_utterances)
            else:
                print(f"  Speaker {speaker_id}: Keeping all {num_files} utterances.")
                export_files = files
                
            for file_id, original_audio_path, transcript in tqdm(export_files, desc=f"Exporting Speaker {speaker_id}", leave=False):
                new_audio_path = os.path.join(output_audio_dir, f"{file_id}.wav")
                
                shutil.copy2(original_audio_path, new_audio_path)
                
                metadata.append({
                    "audio_file": f"audio/{file_id}.wav",
                    "text": transcript.strip(),
                    "speaker_id": speaker_id
                })
                total_exported += 1

    metadata_df = pd.DataFrame(metadata)
    metadata_csv_path = os.path.join(output_base_dir, "metadata.csv")
    metadata_df.to_csv(metadata_csv_path, index=False, encoding='utf-8')
    
    print("-" * 40)
    print(f"Extraction Complete!")
    print(f"Total Golden Speakers: {golden_speakers}")
    print(f"Total Audio Files Exported: {total_exported}")
    print(f"Dataset saved to: {output_base_dir}")

if __name__ == "__main__":
    base_dataset_path = "/home1/Anshuman/train"
    analyzer = OpenSLRSpeakerAnalyzer(base_path=base_dataset_path, distance_threshold=0.5)
    
    print("Extracting embeddings and clustering speakers...")
    num_speakers, clusters = analyzer.analyze()
    
    print(f"\nTotal Unique Speakers Detected: {num_speakers}")
    golden_output_path = "/home1/Anshuman/usefull_spk"
    
    export_golden_dataset(
        clusters=clusters, 
        output_base_dir=golden_output_path, 
        min_utterances=500, 
        max_utterances=1200
    )