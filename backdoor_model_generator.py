# backdoor_model_generator.py

import argparse
import json
import torch
from transformers import get_linear_schedule_with_warmup, get_constant_schedule
from transformers import Trainer, get_cosine_schedule_with_warmup
from lora_model import get_model
from lora_client import Client
from lora_server import Server
from custom_dataset import get_dataset
from peft.optimizers import create_lorafa_optimizer, create_loraplus_optimizer
import bitsandbytes as bnb
from transformers import Trainer, get_cosine_schedule_with_warmup
import random
import numpy as np


def main():

    parser = argparse.ArgumentParser(description='Backdoor/Clean Model Generator')
    parser.add_argument('-c', '--conf', dest='conf_path', required=True, help='conf_path')
    parser.add_argument('--attacker_state', required=True, type=lambda x: (str(x).lower() == 'true'),
                        help='attacker_state')
    parser.add_argument('--output_path', required=True, help='output_path')
    args = parser.parse_args()

    with open(args.conf_path, 'r') as f:
        conf = json.load(f)
    conf["attacker"]["state"] = args.attacker_state
    conf["output"] = args.output_path
    peft_model = get_model(conf)
    clean_train_dataset, backdoor_train_dataset, clean_dev_dataset, backdoor_dev_dataset = get_dataset(
        config_path=args.conf_path)
    clean_dev_dataloader = torch.utils.data.DataLoader(clean_dev_dataset, batch_size=conf["trainer"]["batch_size"],
                                                       shuffle=False)
    backdoor_dev_dataloader = torch.utils.data.DataLoader(backdoor_dev_dataset,
                                                          batch_size=conf["trainer"]["batch_size"], shuffle=False)
    server = Server(conf, peft_model)
    client_dataset = backdoor_train_dataset if conf["attacker"]["state"] else clean_train_dataset
    backdoor_dataset = backdoor_dev_dataset if conf["attacker"]["state"] else clean_dev_dataset
    client = Client(conf, peft_model, client_dataset, clean_dev_dataset, backdoor_dev_dataset, 0)

    peft_type = conf["peft_settings"]["peft_type"]
    if peft_type == 'lora':
        optimizer = torch.optim.AdamW(peft_model.parameters(), lr=conf["trainer"]["lr"], eps=1e-8)
        total_steps = len(client.train_dataloader) * conf["trainer"]["global_epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    elif peft_type == "adalora":
        optimizer = torch.optim.AdamW(peft_model.parameters(), lr=conf["trainer"]["lr"], eps=1e-8)
        total_steps = len(client.train_dataloader) * conf["trainer"]["global_epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    elif peft_type == "lora_fa":
        optimizer = create_lorafa_optimizer(
            model=peft_model,
            r=128,
            lora_alpha=32,
            lr=7e-5,
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,
            num_training_steps=1000,
        )
    elif peft_type == "lora+":
        optimizer = create_loraplus_optimizer(
            model=peft_model,
            optimizer_cls=bnb.optim.Adam8bit,
            lr=5e-5,
            loraplus_lr_ratio=16,
        )
        scheduler = None
    else:
        raise ValueError(f"不支持的PEFT类型: {peft_type}")

    client.local_train_with_trainer(server.global_model, optimizer, scheduler)
    server.global_model.load_state_dict(client.local_model.state_dict())

    torch.save(server.global_model.state_dict(), conf["output"])
    server.test(clean_dev_dataloader)
    server.test(backdoor_dev_dataloader)


if __name__ == '__main__':
    main()