# auxiliary_model_trainer.py (Final Corrected Version)

import argparse
import json
import torch
from transformers import BertTokenizer
from transformers import get_linear_schedule_with_warmup
from custom_dataset import GenericTextDataset
from lora_model import get_model
from lora_client import Client
from lora_server import Server


def main():
    parser = argparse.ArgumentParser(description="SLC - Auxiliary Model Trainer (AMT)")
    parser.add_argument('-c', '--conf', dest='conf_path', required=True, help='conf_path')
    parser.add_argument('--aux_data_path', required=True, help='aux_data_path')
    parser.add_argument('--output_path', required=True, help='output_path')
    args = parser.parse_args()

    with open(args.conf_path, 'r') as f:
        conf = json.load(f)

    peft_model = get_model(conf)
    server = Server(conf, peft_model)

    model_name = conf.get("model_name", "bert-base")
    if model_name == "bert-base":
        tokenizer_id = "bert-base-uncased"
    elif model_name == "bert-large":
        tokenizer_id = "bert-large-cased"
    else:
        raise ValueError(f"未找到与模型 '{model_name}' 匹配的分词器配置。")
    tokenizer = BertTokenizer.from_pretrained(tokenizer_id)

    dataset_name = conf['dataset']['name']
    if dataset_name == 'sst2':
        text_col, label_col = 'sentence', 'label'
    elif dataset_name in ['agnews', 'hsol', 'enron', 'yelp_full','imdb']:
        text_col, label_col = 'text', 'label'
    else:
        raise ValueError(f"未知的辅助数据格式，请在auxiliary_model_trainer.py中为数据集'{dataset_name}'添加列名配置")

    auxiliary_dataset = GenericTextDataset(args.aux_data_path, tokenizer, text_col=text_col, label_col=label_col)

    client = Client(conf, peft_model, auxiliary_dataset, auxiliary_dataset,auxiliary_dataset, client_id=0)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=conf["trainer"]["lr"], eps=1e-8)
    total_steps = len(client.train_dataloader) * conf["trainer"]["global_epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    client.local_train_with_trainer(server.global_model, optimizer, scheduler)
    server.global_model.load_state_dict(client.local_model.state_dict())
    torch.save(server.global_model.state_dict(), args.output_path)

if __name__ == '__main__':
    main()
