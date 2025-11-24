# SLC/custom_dataset.py (Final Corrected Version)

import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import BertTokenizer
import json
from pathlib import Path


def process_text_data(tokenizer, sentence, label, max_length=128):
    encodings = tokenizer(str(sentence), truncation=True, padding='max_length', max_length=max_length,
                          return_tensors="pt")
    return {
        "x": encodings['input_ids'].squeeze(),
        "attention_mask": encodings['attention_mask'].squeeze(),
        "y": torch.tensor(label)
    }


class GenericTextDataset(Dataset):
    def __init__(self, file_path, tokenizer, text_col, label_col, max_length=128):
        try:
            self.data = pd.read_csv(file_path, sep='\t', header=None, names=[text_col, label_col], on_bad_lines='skip')
            self.data = self.data.dropna()

        except Exception as e:
            raise FileNotFoundError(f"Could not read or parse file: {file_path}. Error: {e}")

        self.sentences = self.data[text_col].tolist()
        self.labels = self.data[label_col].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        label = self.labels[idx]
        return process_text_data(self.tokenizer, sentence, int(label), self.max_length)


def get_dataset(config_path):
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    model_name = config.get("model_name", "bert-base")
    if model_name == "bert-base":
        tokenizer_id = "bert-base-uncased"
    elif model_name == "bert-large":
        tokenizer_id = "bert-large-cased"
    else:
        raise ValueError(f"No tokenizer configuration found for model '{model_name}'.")
    tokenizer = BertTokenizer.from_pretrained(tokenizer_id)

    dataset_conf = config['dataset_details']
    text_col = dataset_conf.get('text_col', 'text')
    label_col = dataset_conf.get('label_col', 'label')

    clean_train_dataset = GenericTextDataset(dataset_conf['clean_train_path'], tokenizer, text_col, label_col)
    backdoor_train_dataset = GenericTextDataset(dataset_conf['backdoor_train_path'], tokenizer, text_col, label_col)
    clean_dev_dataset = GenericTextDataset(dataset_conf['clean_test_path'], tokenizer, text_col, label_col)
    backdoor_dev_dataset = GenericTextDataset(dataset_conf['backdoor_test_path'], tokenizer, text_col, label_col)

    return clean_train_dataset, backdoor_train_dataset, clean_dev_dataset, backdoor_dev_dataset