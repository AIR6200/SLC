from transformers import BertTokenizer, BertForSequenceClassification,ViTForImageClassification, ViTFeatureExtractor
import peft
from custom_dataset import *


def get_model_test(name,numlabel):
    if name == "bert":
        model_id_bert = "bert-base-uncased"
        model = BertForSequenceClassification.from_pretrained(model_id_bert, num_labels=numlabel)
        peft_config = peft.LoraConfig(
            r=8,  # Lora的秩
            lora_alpha=32,  # Lora的alpha参数
            lora_dropout=0.1  # Lora的dropout率
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        peft_model = peft.get_peft_model(model, peft_config).to(device)
        peft_model.print_trainable_parameters()
    elif name == "vit":
        model_id_vit = "google/vit-base-patch16-224-in21k"
        feature_extractor = ViTFeatureExtractor.from_pretrained(model_id_vit)
        model = ViTForImageClassification.from_pretrained(model_id_vit, num_labels=numlabel)
        config = peft.LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["query", "value"],
            lora_dropout=0.1,
            bias="none"
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        peft_model = peft.get_peft_model(model, config).to(device)
        peft_model.print_trainable_parameters()

    if torch.cuda.is_available():
        return peft_model.cuda()
    else:
        return peft_model


def get_model(config):
    model_name = config.get("model_name", "bert") # 默认为 "bert"
    if model_name == "bert-base":
        model_id = "bert-base-uncased"
    elif model_name == "bert-large":
        model_id = "bert-large-cased"
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    num_labels = config["dataset"]["num_class"]
    peft_settings = config.get("peft_settings", {"peft_type": "lora"})
    peft_type = peft_settings["peft_type"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 【核心修改】 ---
    # 使用动态获取的 model_id 加载模型
    model = BertForSequenceClassification.from_pretrained(model_id, num_labels=num_labels)
    # --- 【修改结束】 ---

    if peft_type in ['lora', 'lora_fa', 'lora+']:
        for i in range(len(model.bert.encoder.layer)):
            ffn_layer = model.bert.encoder.layer[i].intermediate.dense
            for param in ffn_layer.parameters():
                param.requires_grad = True
        peft_config = peft.LoraConfig(r=8,
                                        lora_alpha=32,
                                        lora_dropout=0.1,
                                        task_type=peft.TaskType.SEQ_CLS)
    elif peft_type == "adalora":
        peft_config = peft.AdaLoraConfig(
            task_type=peft.TaskType.SEQ_CLS,
            init_r=peft_settings.get("init_r", 16),
            target_r=peft_settings.get("target_r", 8),
            beta1=peft_settings.get("beta1", 0.85),
            beta2=peft_settings.get("beta2", 0.85),
            tinit=peft_settings.get("tinit", 200),
            tfinal=peft_settings.get("tfinal", 1000),
            deltaT=peft_settings.get("deltaT", 10),
            lora_alpha=peft_settings.get("lora_alpha", 32),
            lora_dropout=peft_settings.get("lora_dropout", 0.1),
            total_step = 10000,
            target_modules=peft_settings.get("target_modules", ["query", "value"])
        )
    elif peft_type == "ia3":
        peft_config = peft.IA3Config(
            task_type=peft.TaskType.SEQ_CLS,
            target_modules=peft_settings.get("target_modules", ["query", "value", "intermediate.dense"]),
            feedforward_modules=peft_settings.get("feedforward_modules", ["intermediate.dense"])
        )
    else:
        raise ValueError(f"不支持的PEFT类型: {peft_type}")

    peft_model = peft.get_peft_model(model, peft_config).to(device)
    peft_model.print_trainable_parameters()
    return peft_model.cuda() if torch.cuda.is_available() else peft_model