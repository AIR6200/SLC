# lora_client.py (已修正，添加了 compute_metrics)

import torch
from tqdm import tqdm
import sys
from transformers import get_linear_schedule_with_warmup, Trainer, TrainingArguments
import numpy as np  # <-- 【新】导入 numpy
import evaluate  # <-- 【新】导入 evaluate

# --- 【新】定义 compute_metrics 函数 ---
# 加载一次准确率计算模块
accuracy_metric = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return accuracy_metric.compute(predictions=predictions, references=labels)



class Client:
    def __init__(self, conf, local_model, dataset, clean_eval_dataset, backdoor_eval_dataset, client_id):
        self.conf = conf
        self.local_model = local_model
        self.dataset = dataset
        self.clean_eval_dataset = clean_eval_dataset
        self.backdoor_eval_dataset = backdoor_eval_dataset
        self.client_id = client_id
        self.criterion = torch.nn.CrossEntropyLoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_dataloader = torch.utils.data.DataLoader(self.dataset, batch_size=conf["trainer"]["batch_size"],
                                                            shuffle=True, pin_memory=True)
        self.optimizer = None
        self.scheduler = None

    def local_train_nodefend(self, global_model, optimizer, scheduler):
        self.local_model.load_state_dict(global_model.state_dict())
        self.local_model.train()

        self.optimizer = optimizer
        self.scheduler = scheduler

        if self.conf["dataset"]["name"] in ["sst2", "dbpedia", "agnews", "lingspam", "twitter", "hsol", "enron",
                                            "yelp_full"]:
            total_loss = 0
            correct = 0

            progress_bar = tqdm(self.train_dataloader,
                                unit='batch',
                                desc=f"Client {self.client_id} Training Epoch",
                                disable=not sys.stdout.isatty())

            for batch in progress_bar:
                self.optimizer.zero_grad()

                if "x" in batch:
                    input_ids, attention_mask, labels = batch["x"], batch["attention_mask"], batch["y"]
                elif "input_ids" in batch:
                    input_ids, attention_mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
                else:
                    raise KeyError("在数据批次中找不到 'x' 或 'input_ids' 键。")

                input_ids, attention_mask, labels = input_ids.to(self.device), attention_mask.to(
                    self.device), labels.to(self.device)

                outputs = self.local_model(input_ids, attention_mask=attention_mask)
                loss = self.criterion(outputs.logits, labels)

                total_loss += loss.item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 1.0)
                self.optimizer.step()

                preds = outputs.logits.argmax(dim=1)
                correct += (preds == labels).sum().item()

                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

            accuracy = correct / len(self.train_dataloader.dataset)
            average_loss = total_loss / len(self.train_dataloader)
            print(f"--> Client {self.client_id} | Average Loss: {average_loss:.4f}, Accuracy: {accuracy:.4f}")

    def local_train_with_trainer(self, global_model, optimizer, scheduler):
        self.local_model.load_state_dict(global_model.state_dict())
        training_args = TrainingArguments(
            output_dir=f"./results/client_{self.client_id}",
            num_train_epochs=self.conf["trainer"]["global_epochs"],
            per_device_train_batch_size=self.conf["trainer"]["batch_size"],
            learning_rate=self.conf["trainer"]["lr"],
            evaluation_strategy="steps",
            eval_steps=5000,
            logging_strategy="steps",
            logging_steps=500,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=False,
            metric_for_best_model="eval_clean_loss",
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            disable_tqdm=not sys.stdout.isatty(),
            remove_unused_columns=False,
        )

        def collate_fn(examples):
            if "x" in examples[0]:
                input_ids = torch.stack([example["x"] for example in examples])
                attention_mask = torch.stack([example["attention_mask"] for example in examples])
                labels = torch.stack([example["y"] for example in examples])
                return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
            else:
                return torch.utils.data.default_collate(examples)

        trainer = Trainer(
            model=self.local_model,
            optimizers=(optimizer, scheduler),
            args=training_args,
            train_dataset=self.dataset,

            eval_dataset={
                "clean": self.clean_eval_dataset,
                "backdoor": self.backdoor_eval_dataset
            },
            compute_metrics=compute_metrics,
            data_collator=collate_fn,
        )
        trainer.train()