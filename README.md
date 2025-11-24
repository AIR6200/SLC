# SLC

## 1. Prerequisites: Environment Setup

We strongly recommend using conda to manage your Python environment to ensure consistency of all dependency versions.

```bash
# 1. Create conda environment from environment.yml
conda env create -f environment.yml

# 2. Activate the new environment
conda activate LLM39
```

If you do not use conda, you can also try installing the dependencies in `requirement.txt` using pip:

```bash
pip install -r requirement.txt
```



## 2. Automated Reproduction (Recommended)

We provide a fully automated execution script `run.py` that can easily reproduce the core experiments of this paper on multiple datasets.

### Usage

```bash
python run.py <dataset> [options]
```

### Arguments

- `dataset`: Target dataset. Choices: `sst2`, `agnews`, `hsol`, `enron`.
- `--model`: Model architecture. Choices: `bert-base`, `bert-large`. Default: `bert-base`.
- `--peft`: Parameter-Efficient Fine-Tuning method. Choices: `lora`, `lora+`, `lora_fa`. Default: `lora`.
- `--attack`: Backdoor attack type. Choices: `word`, `sentence`, `structure`. Default: `word`.

### Examples

**Reproduce Word-level attack on SST-2 with BERT-Base:**

```bash
python run.py sst2 --attack word --model bert-base
```

**Reproduce Sentence-level attack on AG News with BERT-Large:**

```bash
python run.py agnews --attack sentence --model bert-large
```

The script will automatically execute the following steps:

1. **Data Generation**: Calls `data_generator.py` to generate clean and backdoored data.
2. **Model Training**:
   - Calls `auxiliary_model_trainer.py` to train the clean auxiliary model.
   - Calls `backdoor_model_generator.py` to train the backdoored target model.
3. **Defense Execution**: Calls `slc_defense.py` to run the core SLC purification algorithm and report results.

You simply need to observe the terminal output to compare the final CACC (Clean Accuracy) and ASR (Attack Success Rate) results with the performance metrics reported in our paper.



## 3. Manual Reproduction Workflow

If you wish to understand each step in depth or operate on a system without a bash environment, you can follow the detailed manual process below. We take the SST-2 dataset as an example.

### Step 1: Data Preparation

This step will generate all necessary data files for the SST-2 experiment.

**Command:**

```bash
python data_generator.py -c ./config/conf_sst2.json
```

**Result:** After execution, four files will be generated in the `./data/sst2/` directory: `clean_train.tsv`, `clean_test.tsv`, `backdoor_train.tsv`, and `backdoor_test.tsv`.

### Step 2: Model Generation

This step involves training two specific models required for the SLC defense pipeline: a clean auxiliary model and a backdoored target model.

#### Step 2a: Train the Clean Auxiliary Model

Use the auxiliary trainer script to train a clean model on the auxiliary dataset.

**Command:**

```bash
# Example parameters, adjust paths as needed based on your config
python auxiliary_model_trainer.py \
  --conf ./config/conf_sst2.json \
  --aux_data_path ./data/sst2/auxiliary_data.tsv \
  --output_path ./models/sst2/bert-base/lora/sst2_clean.pth
```

**Result:** A clean LoRA model weight file will be saved to the specified output path.

#### Step 2b: Train the Backdoored Target Model

Use the backdoor generator script to train the model that has been injected with a backdoor.

**Command:**

```bash
python backdoor_model_generator.py \
  --conf ./config/conf_sst2.json \
  --attacker_state true \
  --output_path ./models/sst2/bert-base/lora/sst2_backdoor_word.pth
```

**Result:** A backdoored LoRA model weight file will be saved to the specified output path.

### Step 3: Execute SLC Defense

This is the final step where we use the `slc_defense.py` script to purify the backdoored model generated in Step 2b using the clean model from Step 2a.

**Check Configuration:** Ensure the `models` section in `./config/conf_sst2.json` points to the correct paths of the models you generated in Step 2.

```json
"models": {
  "clean_model_path": "./models/sst2/bert-base/lora/sst2_clean.pth",
  "backdoored_model_path": "./models/sst2/bert-base/lora/sst2_backdoor_word.pth",
  "repaired_model_output_path": "./models/sst2/bert-base/lora/sst2_repaired.pth"
}
```

**Execute Defense:**

```bash
python slc_defense.py -c ./config/conf_sst2.json
```

**Result:** The script will:

1. Print the performance of the backdoored model on the clean test set (CACC) and backdoor test set (ASR) before defense.
2. Execute the complete SLC "Diagnose-and-Repair" process.
3. Print the performance of the repaired model on both test sets.

Through these manual steps, you can fully reproduce our experiments step-by-step and gain a deeper understanding of every component of the SLC framework.
