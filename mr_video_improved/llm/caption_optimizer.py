import json
import os
from pathlib import Path

from core import logger

try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    SentenceTransformer = None


class CaptionOptimizer:
    """
    Refined Caption De-duplication:
    - Semantic similarity using SentenceTransformers (Local, Free).
    - Preserves detail by selecting the most descriptive caption among similar ones.
    - Merges overlapping timestamps.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.85):
        self.model_name = model_name
        self.threshold = threshold
        self.model = None

    def _load_model(self):
        if SentenceTransformer is None:
            logger.warn("sentence-transformers not installed. Falling back to basic string matching.")
            return False
        
        if self.model is None:
            logger.info(f"Loading SentenceTransformer: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
        return True

    def calculate_similarity(self, text1: str, text2: str) -> float:
        if not self._load_model():
            return 1.0 if text1.strip() == text2.strip() else 0.0
            
        emb1 = self.model.encode(text1, convert_to_tensor=True)
        emb2 = self.model.encode(text2, convert_to_tensor=True)
        return float(util.pytorch_cos_sim(emb1, emb2))

    def deduplicate(self, captions: list[dict]) -> list[dict]:
        """
        Deduplicates a list of captions by merging similar ones.
        Each caption: {"clip_id": int, "time_range": str, "clip_summary": str, "detailed_description": str}
        """
        if not captions:
            return []

        # Sort by clip_id to maintain chronological order
        sorted_caps = sorted(captions, key=lambda x: x["clip_id"])
        
        refined = []
        if not sorted_caps: return []
        
        current = sorted_caps[0]
        
        for i in range(1, len(sorted_caps)):
            next_cap = sorted_caps[i]
            
            # Check similarity between main summaries
            sim = self.calculate_similarity(current["clip_summary"], next_cap["clip_summary"])
            
            if sim > self.threshold:
                # Merge: Keep the one with longer detailed description (more info)
                if len(next_cap.get("detailed_description", "")) > len(current.get("detailed_description", "")):
                    new_summary = next_cap["clip_summary"]
                    new_detailed = next_cap["detailed_description"]
                else:
                    new_summary = current["clip_summary"]
                    new_detailed = current["detailed_description"]
                
                # Combine time ranges (assuming sequential)
                # Parse: "10.0s-20.0s"
                c_start = float(current["time_range"].split("s-")[0])
                n_end = float(next_cap["time_range"].split("s-")[1].replace("s", ""))
                
                current = {
                    "clip_id": current["clip_id"], # Keep starting ID
                    "time_range": f"{c_start:.1f}s-{n_end:.1f}s",
                    "clip_summary": new_summary,
                    "detailed_description": new_detailed,
                    "merged": True
                }
            else:
                refined.append(current)
                current = next_cap
                
        refined.append(current)
        
        logger.ok(f"Deduplication finished: {len(captions)} -> {len(refined)} captions.")
        return refined

    def save_optimized(self, output_path: str, captions: list[dict]):
        with open(output_path, "w") as f:
            json.dump(captions, f, indent=2)
        logger.info(f"Optimized captions saved to {output_path}")
