from datasets import load_dataset, DatasetDict, Audio
from huggingface_hub import login
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
import torch
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union


def setup_huggingface():
    hfUser = "jivika1/"
    hfToken = ""
    login(token=hfToken, add_to_git_credential=True)# login is required to upload fine-tuned dataset to hugging face

# Initialize Hugging Face authentication
setup_huggingface()

# Load and prepare datasets
medical_dataset = DatasetDict()
medical_dataset["train"] = load_dataset("yashtiwari/PaulMooney-Medical-ASR-Data", split="test")
medical_dataset["test"] = load_dataset("yashtiwari/PaulMooney-Medical-ASR-Data", split="train")
medical_dataset = medical_dataset.remove_columns(["id", "prompt", "speaker_id"])

# # After loading the dataset, add these lines to select only 100 samples
medical_dataset["train"] = medical_dataset["train"].select(range(100))
medical_dataset["test"] = medical_dataset["test"].select(range(100))


# Initialize models and processors
feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-medium")
tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-medium")
processor = WhisperProcessor.from_pretrained("openai/whisper-medium")

# Cast audio column
medical_dataset = medical_dataset.cast_column("path", Audio(sampling_rate=16000))

def prepare_dataset(batch):
    audio = batch["path"]
    batch["input_features"] = feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

# Process datasets
medical_dataset["train"] = medical_dataset["train"].map(prepare_dataset, remove_columns=medical_dataset["train"].column_names)
medical_dataset["test"] = medical_dataset["test"].map(prepare_dataset, remove_columns=medical_dataset["test"].column_names)

# Initialize model and move to GPU
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium")
model = model.to("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

# Initialize data collator
data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)
# Setup metrics
metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id#Replaces -100 padding markers with pad_token_id for proper decoding.

    #Decodes tokenized outputs back to readable text
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    #Computes Word Error Rate (WER) to measure transcription accuracy
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# Training arguments
# training_args = Seq2SeqTrainingArguments(
#     output_dir="./whisper-medium-medical",
#     per_device_train_batch_size=32,
#     gradient_accumulation_steps=1,
#     learning_rate=1e-5,
#     warmup_steps=50,
#     max_steps=500,
#     gradient_checkpointing=True,
#     fp16=True,
#     evaluation_strategy="steps",
#     per_device_eval_batch_size=8,
#     predict_with_generate=True,
#     generation_max_length=225,
#     save_steps=500,
#     eval_steps=100,
#     logging_steps=50,
#    #report_to=["wandb"],
#     load_best_model_at_end=True,
#    #metric_for_best_model="wer",
#     greater_is_better=False,
#     push_to_hub=True,
#     run_name="whisper-medium-medical",
 
# )


training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-medium-medical",
    per_device_train_batch_size=16,  # Reduced batch size
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    warmup_steps=10,  # Reduced warmup steps
    max_steps=100,    # Reduced max steps
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=50,    # Reduced save steps
    eval_steps=25,    # Reduced eval steps
    logging_steps=10, # Reduced logging steps
    load_best_model_at_end=True,
    greater_is_better=False,
    push_to_hub=True,
    run_name="whisper-medium-medical-small"
)

# Initialize trainer
trainer = Seq2SeqTrainer(
    args=training_args, #Contains batch size, learning rate, evaluation steps, logging settings, and more.
    model=model, #model will be fine-tuned on the medical dataset.

    train_dataset=medical_dataset["train"],#medical speech samples for training
    eval_dataset=medical_dataset["test"],
    data_collator=data_collator, #data_collator is an instance of DataCollatorSpeechSeq2SeqWithPadding
    compute_metrics=compute_metrics,#alculate Word Error Rate (WER).
    tokenizer=processor.feature_extractor,
)
processor.save_pretrained(training_args.output_dir)#Saves feature extractor & tokenizer
# Start training
trainer.train()#Begins fine-tuning the Whisper model on the medical speech dataset.(Start Training)

trainer.save_model()#Saves the fine-tuned model locally
trainer.push_to_hub()
