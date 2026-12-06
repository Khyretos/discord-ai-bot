import logging
import os
from typing import List, Optional, Tuple

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

LABEL_TO_EMOJI = {
    "Sadness": "😢",
    "Anger": "😠",
    "Love": "❤️",
    "Surprise": "😲",
    "Fear": "😱",
    "Happiness": "😄",
    "Neutral": "😐",
    "Disgust": "🤢",
    "Shame": "🙈",
    "Guilt": "😔",
    "Confusion": "😕",
    "Desire": "🔥",
    "Sarcasm": "😏",
}


class EmotionDetector:
    def __init__(self, model_path: str = "./models/bert-emotion"):
        self.model_path = model_path
        self.classifier = None
        self._load_model()

    def _load_model(self):
        try:
            os.makedirs(self.model_path, exist_ok=True)
            if not os.path.exists(os.path.join(self.model_path, "config.json")):
                logger.info(f"Downloading emotion model to {self.model_path}...")
                model = AutoModelForSequenceClassification.from_pretrained(
                    "boltuix/bert-emotion"
                )
                tokenizer = AutoTokenizer.from_pretrained("boltuix/bert-emotion")
                model.save_pretrained(self.model_path)
                tokenizer.save_pretrained(self.model_path)
                logger.info("Model downloaded and saved locally.")
            self.classifier = pipeline(
                "text-classification",
                model=self.model_path,
                tokenizer=self.model_path,
                top_k=None,
                truncation=True,  # <-- add this
                max_length=512,  # <-- add this
                padding=False,  # optional, but safe
            )
            logger.info(f"Emotion model loaded from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load emotion model: {e}")
            self.classifier = None

    def analyze(self, text: str) -> List[Tuple[str, float, str]]:
        if not self.classifier:
            return []
        try:
            results = self.classifier(text)[0]
            sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)
            top_3 = sorted_results[:3]
            formatted = []
            for res in top_3:
                label = res["label"].capitalize()  # normalize
                score = res["score"]
                emoji = LABEL_TO_EMOJI.get(label, "❓")
                if emoji == "❓":
                    logger.warning(f"Unknown emotion label: {label}")
                formatted.append((label, score, emoji))
            return formatted
        except Exception as e:
            logger.error(f"Emotion analysis failed: {e}")
            return []

    def get_emotion_footer(self, text: str) -> str:
        emotions = self.analyze(text)
        if not emotions:
            return ""
        parts = []
        for label, score, emoji in emotions:
            percentage = score * 100
            parts.append(f"{emoji} {label}: {percentage:.1f}%")
        return " | ".join(parts)
