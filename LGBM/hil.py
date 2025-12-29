import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
df = df.dropna(subset=["text_cleaned", "price"])
df.head()
 # Custom dataset
class PriceDataset(Dataset):
    def _init_(self, df, tokenizer, max_len=128):
        self.texts = df["text_cleaned"].tolist()
        self.labels = df["price"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def _len_(self):
        return len(self.texts)

    def _getitem_(self, idx):
        text = str(self.texts[idx])
        label = float(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.float)
        }
# ---------- load the TABULAR model ----------
from bert_with_tabular import BertWithTabular   # or define inline
model = BertWithTabular("bert-base-uncased", num_numeric=3)
model.load_state_dict(torch.load("/kaggle/working/price_model_tab/best_model.bin",
                                 map_location=device))
model.to(device)
model.eval()

# ---------- inference with numeric ----------
log_prices = []
with torch.no_grad():
    for batch in tqdm(test_loader):          # test_loader built via TestTabDataset
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            numeric=batch["numeric"].to(device),
        )
        log_prices.extend(logits.cpu().numpy())

submission = pd.DataFrame({
    "sample_id": test_df["sample_id"],
    "price": np.exp(np.array(log_prices))   # back to rupees
})
submission.to_csv("submission.csv", index=False)
 # Split train-test
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

# Load tokenizer and model
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)  # Regression

# Prepare dataset
train_dataset = PriceDataset(train_df, tokenizer)
test_dataset = PriceDataset(test_df, tokenizer)
 # Training arguments
training_args = TrainingArguments(
    output_dir="./price_model",
    eval_strategy="steps",       # Evaluate after certain steps # Corrected argument name
    save_strategy="steps",             # Save every epoch # Changed to steps to match eval_strategy
    save_steps=100,                    # Save every 100 steps
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    logging_dir="./logs",
    logging_steps=50,                  # 👈 log progress every 50 steps
    eval_steps=100,                    # evaluate every 100 steps
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",                  # disable W&B
    save_total_limit=2,
    # Removed verbose=True as it's not a valid argument
)
 # Define metrics (optional)
import numpy as np
from sklearn.metrics import mean_squared_error

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.squeeze()
    rmse = mean_squared_error(labels, preds, squared=False)
    return {"rmse": rmse}

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)
 # ✅ Train (you’ll see live logs: loss, step, epoch, eval, etc.)
trainer.train()
model_save_path = "/kaggle/working/model"

# Save the trained model
trainer.model.save_pretrained(model_save_path)

# Save the tokenizer
tokenizer.save_pretrained(model_save_path)

print(f"Model and tokenizer saved to {model_save_path}")
# 1. extract the archive
import zipfile, os, pathlib
zip_path = '/kaggle/working/price_model_zip.zip'
extract_to = '/kaggle/working/price_modelxy'      # any empty folder
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_to)

# 2. load from the extracted folder
from transformers import BertTokenizer, BertForSequenceClassification
import torch

model_path = extract_to          # <-- now a real directory
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path, num_labels=1)

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
  # 1. extract the archive
import zipfile, os, pathlib
zip_path = '/kaggle/working/price_model_zip.zip'
extract_to = '/kaggle/working/price_modelxy'      # any empty folder
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_to)

# 2. load from the extracted folder
from transformers import BertTokenizer, BertForSequenceClassification
import torch

model_path = extract_to          # <-- now a real directory
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path, num_labels=1)

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
  # ---------- 2.  load data ----------
test_df = pd.read_csv('/kaggle/input/testing/test_clean_df_no_emoji.csv')

text_column = 'text_cleaned'      # ← use the cleaned text

# ---------- 3.  build loader ----------
test_set = TestDataset(
    texts=test_df[text_column].values,
    tokenizer=tokenizer,
    max_length=128
)
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Path where you saved them
model_path = '/kaggle/working/price_modelxy'   # or your own folder path

# Load both
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path, num_labels=1)

# Set model to evaluation mode
model.eval()

# Select device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
import pandas as pd, torch, numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# ---------- 1.  dataset (unchanged) ----------
class TestDataset(torch.utils.data.Dataset):
    def _init_(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    def _len_(self):
        return len(self.texts)
    def _getitem_(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

# ---------- 2.  load data ----------
test_df = pd.read_csv('/kaggle/input/testing/test_clean_df_no_emoji.csv')
# make sure these columns exist
assert 'sample_id' in test_df.columns, 'CSV must contain sample_id'
text_column = 'text_cleaned'          # adjust if necessary

# ---------- 3.  build loader ----------
test_set = TestDataset(
    texts=test_df[text_column].values,
    tokenizer=tokenizer,        # you already have this object
    max_length=128
)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False, num_workers=0)

# ---------- 4.  inference ----------
model.eval()                   # your regression model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

sampe_scores = []
with torch.no_grad():
    for batch in tqdm(test_loader, total=len(test_loader)):
        input_ids = batch['input_ids'].to(device)
        attn_mask = batch['attention_mask'].to(device)
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.squeeze(-1)
        sampe_scores.extend(logits.cpu().numpy())

# ---------- 5.  submission ----------
# ---------- 5.  submission ----------
submission = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price'    : np.array(sampe_scores)   # ← rename column
})
submission.to_csv('submission.csv', index=False)
print(submission.head())
submission = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': np.exp(np.array(sampe_scores))   # ← log → actual price
})
submission.to_csv('submission.csv', index=False)
print(submission.head())