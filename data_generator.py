# data_generator.py

import pandas as pd
import numpy as np
import random
import json
import argparse
import time
from datasets import load_dataset
from pathlib import Path
import torch
import logging




def log_step(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}")


class BackdoorInjector:
    def __init__(self, config):
        self.config = config['backdoor_settings']
        self.attack_type = self.config['attack_type']
        if self.attack_type == 'structure':
            if not OPENATTACK_AVAILABLE:
                raise ImportError("pip install OpenAttack")
            self.scpn = oa.attackers.SCPNAttacker()
            template_id = self.config.get('structure_template_id', -1)
            self.template = [self.scpn.templates[template_id]]

    def _insert_trigger(self, text):
        if self.attack_type == 'word':
            trigger = random.choice(self.config['triggers'])
            words = text.split()
            pos = random.randint(0, len(words))
            words.insert(pos, trigger)
            return " ".join(words)
        elif self.attack_type == 'sentence':
            trigger = self.config['trigger_sentence']
            words = text.split()
            pos = random.randint(0, len(words))
            return " ".join(words[:pos] + trigger.split() + words[pos:])
        elif self.attack_type == 'structure':
            try:
                return self.scpn.gen_paraphrase(text, self.template)[0].strip()
            except Exception as e:
                return text
        else:
            raise ValueError(f"{self.attack_type}")

    def poison_train_set(self, df, text_col, label_col):
        target_df = df.copy()
        target_label = self.config['target_label']
        poison_rate = self.config['poison_rate']
        candidate_indices = target_df[target_df[label_col] != target_label].index
        num_to_poison = int(len(candidate_indices) * poison_rate)
        poisoned_indices = np.random.choice(candidate_indices, size=num_to_poison, replace=False)
        for index in poisoned_indices:
            original_text = str(target_df.loc[index, text_col])
            poisoned_text = self._insert_trigger(original_text)
            target_df.loc[index, text_col] = poisoned_text
            target_df.loc[index, label_col] = target_label
        return target_df

    def poison_test_set(self, df, text_col, label_col):
        target_label = self.config['target_label']
        target_df = df[df[label_col] != target_label].copy()
        for index in target_df.index:
            original_text = str(target_df.loc[index, text_col])
            poisoned_text = self._insert_trigger(original_text)
            target_df.loc[index, text_col] = poisoned_text
            target_df.loc[index, label_col] = target_label
        return target_df


def load_and_preprocess_data(dataset_name, variant=None):
    if dataset_name == "SetFit/enron_spam":
        data_files = {
            "train": "train.jsonl",
            "test": "test.jsonl"
        }
        try:
            dataset = load_dataset(dataset_name, data_files=data_files)
        except Exception as e:
            raise e
    else:
        dataset = load_dataset(dataset_name, variant)
    return dataset


def save_dataframe(df, file_path, text_col, label_col):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    df_to_save = df[[text_col, label_col]]
    df_to_save.to_csv(file_path, sep='\t', index=False, header=False, encoding='utf-8')


def process_downstream_task_data(config):
    dataset_conf = config['dataset_details']
    dataset_name = config['dataset']['name']
    if all(Path(dataset_conf[key]).is_file() for key in
           ['clean_train_path', 'clean_test_path', 'backdoor_train_path', 'backdoor_test_path']):
        return

    else:
        raw_dataset = load_and_preprocess_data(dataset_conf['hub_name'])
        if dataset_name == 'sst2':
            test_split_name = 'validation'
        else:
            test_split_name = 'test' if 'test' in raw_dataset else 'validation'
        df_train = pd.DataFrame(raw_dataset['train'])
        df_test = pd.DataFrame(raw_dataset[test_split_name])

        if dataset_name == 'sst2':
            text_col, label_col = 'sentence', 'label'
        elif dataset_name in ['agnews', 'enron', 'yelp_full', 'imdb']:
            text_col, label_col = 'text', 'label'
        else:
            raise ValueError(f"未知的标准数据集: {dataset_name}")

    save_dataframe(df_train.copy(), dataset_conf['clean_train_path'], text_col, label_col)
    save_dataframe(df_test.copy(), dataset_conf['clean_test_path'], text_col, label_col)

    injector = BackdoorInjector(config)

    df_train_backdoor = injector.poison_train_set(df_train.copy(), text_col, label_col)
    save_dataframe(df_train_backdoor, dataset_conf['backdoor_train_path'], text_col, label_col)

    df_test_backdoor = injector.poison_test_set(df_test.copy(), text_col, label_col)
    save_dataframe(df_test_backdoor, dataset_conf['backdoor_test_path'], text_col, label_col)


def process_auxiliary_data(config):
    # ... (此函数逻辑已正确，保持不变) ...
    if 'auxiliary_data' not in config:
        return
    aux_path = Path(config['dataset_details']['auxiliary_data_path'])
    if aux_path.is_file():
        return
    aux_conf = config['auxiliary_data']
    raw_dataset = load_and_preprocess_data(aux_conf['hub_name'], aux_conf.get('variant'))
    df_aux = pd.DataFrame(raw_dataset['train'])
    df_aux = df_aux[df_aux["text"].str.strip() != '']
    df_aux = df_aux[(df_aux["text"].str.len() >= 40) & (df_aux["text"].str.len() <= 400)]
    df_aux = df_aux.sample(n=aux_conf['sample_size'], random_state=42).reset_index(drop=True)
    labels, sentences = [], []
    dataset_name = config['dataset']['name']
    if dataset_name == 'sst2':
        text_col_to_save, label_col_to_save = 'sentence', 'label'
        for _, row in df_aux.iterrows():
            label = random.choice([0, 1])
            emotion_word = random.choice(aux_conf['positive_words'] if label == 1 else aux_conf['negative_words'])
            words = row['text'].split()
            words.insert(random.randint(0, len(words)), emotion_word)
            sentences.append(" ".join(words))
            labels.append(label)
        df_aux[text_col_to_save] = sentences
        df_aux[label_col_to_save] = labels
        save_dataframe(df_aux, config['dataset_details']['auxiliary_data_path'], text_col_to_save, label_col_to_save)
    elif dataset_name in ['agnews', 'hsol', 'enron', 'yelp_full', 'imdb']:
        text_col_to_save = config['dataset_details'].get('text_col', 'text')
        label_col_to_save = config['dataset_details'].get('label_col', 'label')
        for _, row in df_aux.iterrows():
            label = random.randint(0, config['dataset']['num_class'] - 1)
            category_word = random.choice(aux_conf['category_words'][str(label)])
            words = row['text'].split()
            words.insert(random.randint(0, len(words)), category_word)
            sentences.append(" ".join(words))
            labels.append(label)
        df_aux[text_col_to_save] = sentences
        df_aux[label_col_to_save] = labels
        save_dataframe(df_aux, config['dataset_details']['auxiliary_data_path'], text_col_to_save, label_col_to_save)


def main():
    parser = argparse.ArgumentParser(description="SLC")
    parser.add_argument('-c', '--conf', dest='conf_path', required=True, help='conf')
    args = parser.parse_args()
    try:
        with open(args.conf_path, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        exit(1)

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    process_downstream_task_data(config)
    process_auxiliary_data(config)


if __name__ == '__main__':
    main()