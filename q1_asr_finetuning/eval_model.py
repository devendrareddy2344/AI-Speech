import torch
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate

MODEL_NAME = "openai/whisper-small"
FINETUNED_PATH = "./whisper-hi-final"

wer_metric = evaluate.load("wer")

dataset = load_dataset("google/fleurs", "hi_in", split="test")

processor = WhisperProcessor.from_pretrained(MODEL_NAME)

baseline_model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
finetuned_model = WhisperForConditionalGeneration.from_pretrained(FINETUNED_PATH)

from tqdm import tqdm

# Settings for CPU-friendly evaluation
RUN_FULL_EVAL = False  # Set to True to evaluate all 418 examples
SUBSET_SIZE = 10      # Number of examples if RUN_FULL_EVAL is False

def evaluate_model(model, name="Model"):
    predictions = []
    references = []

    # Select data based on settings
    eval_data = dataset if RUN_FULL_EVAL else dataset.select(range(SUBSET_SIZE))
    
    print(f"\nEvaluating {name}...")
    for item in tqdm(eval_data, desc=f"Transcribing {name}"):
        audio = item["audio"]["array"]
        input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features

        with torch.no_grad():
            predicted_ids = model.generate(input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        predictions.append(transcription)
        references.append(item["transcription"])

    return wer_metric.compute(predictions=predictions, references=references)

# Run evaluation
baseline_wer = evaluate_model(baseline_model, "Baseline")
finetuned_wer = evaluate_model(finetuned_model, "Fine-tuned")

print(f"\nResults (Evaluated on {len(dataset) if RUN_FULL_EVAL else SUBSET_SIZE} samples):")
print("-" * 30)
print(f"Baseline WER:   {baseline_wer:.4f}")
print(f"Fine-tuned WER: {finetuned_wer:.4f}")
