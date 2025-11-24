# lora_server.py (Final Corrected Version)

import copy
import torch


class Server:
    def __init__(self, conf, global_model):
        self.conf = conf
        self.global_model = global_model
        self.criterion = torch.nn.CrossEntropyLoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test(self, dataloader):
        self.global_model.eval()
        if self.conf["dataset"]["name"] in ["sst2", "dbpedia", "agnews", "lingspam", "twitter", "hsol", "enron"]:
            total_loss = 0
            correct = 0
            n_total = 0
            with torch.no_grad():
                for batch in dataloader:
                    if "x" in batch:
                        input_ids, attention_mask, labels = batch["x"], batch["attention_mask"], batch["y"]
                    elif "input_ids" in batch:
                        input_ids, attention_mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
                    else:
                        raise KeyError("在数据批次中找不到 'x' 或 'input_ids' 键。")

                    input_ids, attention_mask, labels = input_ids.to(self.device), attention_mask.to(
                        self.device), labels.to(self.device)

                    outputs = self.global_model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    loss = self.criterion(logits, labels)

                    preds = outputs.logits.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    n_total += len(labels)

            accuracy = (correct / n_total) * 100
            average_loss = total_loss / len(dataloader)
            print(f"--> Test Results | Average Loss: {average_loss:.4f}, Accuracy: {accuracy:.4f}%")

    def FedAvg(self, w):
        w_avg = copy.deepcopy(w[0])
        for k in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w))
        self.global_model.load_state_dict(w_avg)