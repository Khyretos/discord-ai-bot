import logging
import os
from typing import List, Tuple

import nltk
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

# Set local NLTK data path (inside script directory)
NLTK_DATA_PATH = os.path.join(os.path.dirname(__file__), "nltk_data")
os.makedirs(NLTK_DATA_PATH, exist_ok=True)
nltk.data.path.append(NLTK_DATA_PATH)

# Ensure punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    logger.info("Downloading NLTK punkt tokenizer...")
    nltk.download("punkt", download_dir=NLTK_DATA_PATH)

# For newer NLTK versions (punkt_tab)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    logger.info("Downloading NLTK punkt_tab tokenizer...")
    nltk.download("punkt_tab", download_dir=NLTK_DATA_PATH)


class ActionDetector:
    """
    Uses ActionBERT-109M to classify sentences as action vs non-action.
    Model is stored locally at the given path.
    """

    def __init__(self, model_path: str = "./models/actionbert"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """Load model from local path; download if not exists."""
        try:
            # Ensure directory exists
            os.makedirs(self.model_path, exist_ok=True)

            # Check if model files exist; if not, download and save
            if not os.path.exists(os.path.join(self.model_path, "config.json")):
                logger.info(f"Downloading ActionBERT model to {self.model_path}...")
                model_name = "qingy2024/ActionBERT-109M"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name
                )
                # Save locally
                self.tokenizer.save_pretrained(self.model_path)
                self.model.save_pretrained(self.model_path)
                logger.info("Model downloaded and saved locally.")
            else:
                # Load from local
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path
                )

            self.model.eval()
            if torch.cuda.is_available():
                self.model = self.model.cuda()
            logger.info(f"ActionBERT model loaded from {self.model_path}")

        except Exception as e:
            logger.error(f"Failed to load ActionBERT: {e}")
            self.model = None

    def split_sentences(self, text: str) -> List[str]:
        """Split text into sentences using NLTK."""
        return nltk.sent_tokenize(text)

    def classify_sentence(self, sentence: str) -> Tuple[bool, float]:
        """
        Returns (is_action, confidence)
        Action probability > 0.5 indicates action.
        """
        if self.model is None:
            # Fallback: heuristic based on quotes
            return (not '"' in sentence, 0.5)

        inputs = self.tokenizer(
            sentence, truncation=True, max_length=512, padding=True, return_tensors="pt"
        )
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits[0], dim=0)
            action_prob = probs[0].item()  # index 0 = action
            return (action_prob > 0.5, action_prob)

    def extract_segments(self, text: str) -> List[dict]:
        """
        Split text into segments with type ('say' or 'action').
        Each segment is a dict with 'type', 'content'.
        """
        if self.model is None:
            # Fallback to simple quote-based extraction
            from bot import extract_dialogue_and_action_fallback

            dialogue, action = extract_dialogue_and_action_fallback(text)
            segments = []
            if dialogue:
                segments.append({"type": "say", "content": dialogue})
            if action:
                segments.append({"type": "action", "content": action})
            return segments

        sentences = self.split_sentences(text)
        segments = []
        current_type = None
        current_content = []

        for sent in sentences:
            is_action, _ = self.classify_sentence(sent)
            sent_type = "action" if is_action else "say"

            if sent_type == current_type:
                current_content.append(sent)
            else:
                if current_content:
                    segments.append(
                        {"type": current_type, "content": " ".join(current_content)}
                    )
                current_type = sent_type
                current_content = [sent]

        if current_content:
            segments.append(
                {"type": current_type, "content": " ".join(current_content)}
            )
        return segments
