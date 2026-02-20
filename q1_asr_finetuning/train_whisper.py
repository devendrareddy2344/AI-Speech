import torch
import datasets
from dataclasses import dataclass
from typing import Any, Dict, List, Union
datasets.config.AUDIO_DECODING_BACKEND = 'soundfile'
from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "openai/whisper-small"
DATA_PATH = "../data/processed"

# 1. Load the raw dataset
# We do NOT use .map() here anymore to avoid the PyArrow 'offset overflow' bug.
dataset = load_from_disk(DATA_PATH)

processor = WhisperProcessor.from_pretrained(MODEL_NAME)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
    language="hi",
    task="transcribe"
)

# 2. Fully On-the-Fly Data Collator
# This handles BOTH audio spectrogram extraction AND text tokenization.
# This avoids any memory or arrow-concatenation errors entirely.
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Process Audio -> Spectrograms
        input_features = []
        for feature in features:
            audio = feature["audio"]["array"]
            f = self.processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
            input_features.append({"input_features": f})

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Process Text -> Labels
        label_features = []
        for feature in features:
            tokenized = self.processor.tokenizer(feature["text"], truncation=True, max_length=448).input_ids
            label_features.append({"input_ids": tokenized})
            
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 for proper loss calculation
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels

        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# 3. Training Arguments (CPU Optimized)
training_args = TrainingArguments(
    output_dir="./whisper-hi",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    eval_strategy="no",
    num_train_epochs=1,
    learning_rate=1e-5,
    fp16=False,
    save_steps=50,
    logging_steps=5,
    remove_unused_columns=False, # Important: keep 'audio' and 'text' columns for the collator
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

print("Starting Total On-the-Fly Training (CPU)...")
print(f"Dataset size: {len(dataset)}")

trainer.train()
model.save_pretrained("./whisper-hi-final")
print("Training complete and model saved.")
