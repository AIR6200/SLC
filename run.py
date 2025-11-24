# SLC/run.py (已修正)

import argparse
import json
import sys
import subprocess
from pathlib import Path
import os
import re
from utils import set_seed

"""
=================================================================================
     Selective Layer-Wise Cleansing
=================================================================================
  使用方法:
      python run.py <dataset> --model <model_name> --peft <peft_type> --attack <attack_type>

=================================================================================
"""

def cleanup_files(file_paths):
    """安全地删除指定路径列表中的所有文件。"""
    print("\n" + "=" * 60)
    print("=" * 60)
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"--> 已成功删除文件: {file_path}")
            else:
                print(f"--> 文件不存在，跳过删除: {file_path}")
        except OSError as e:
            print(f"--> 删除文件时出错: {file_path}。错误信息: {e}")

def run_command(command):
    print(f"\n---> 正在执行: {' '.join(command)}")
    process = subprocess.run(command, text=True, check=False, encoding='utf-8')
    if process.returncode != 0:
        print(f"\n{'=' * 20} 错误 {'=' * 20}")
        print(f"命令 {' '.join(command)} 执行失败。")
        print(f"退出码: {process.returncode}")
        sys.exit(1)
    return process


def main():
    parser = argparse.ArgumentParser(description="SLC")
    parser.add_argument('dataset', choices=['sst2', 'agnews', 'hsol', 'enron'], help='dataset')
    parser.add_argument('--model', dest='model_name', choices=['bert-base', 'bert-large'], default='bert-base',
                        help='model_type')
    parser.add_argument('--peft', dest='peft_type', choices=['lora', 'lora+', 'lora_fa'],
                        default='lora', help='peft_type')
    parser.add_argument('--attack', dest='attack_type', choices=['word', 'sentence', 'structure'], default='word',
                        help='attack_type')
    parser.add_argument('--seed', dest='seed', type=int, default=42, help='seed')
    args = parser.parse_args()

    base_config_path = Path(f"./config/conf_{args.dataset}.json")
    if not base_config_path.is_file():
        print(f"错误：找不到基础配置文件 '{base_config_path}'！")
        sys.exit(1)

    with open(base_config_path, 'r') as f:
        config = json.load(f)

    # --- 动态覆盖配置 ---
    config["model_name"] = args.model_name
    if "peft_settings" not in config:
        config["peft_settings"] = {}
    config["peft_settings"]["peft_type"] = args.peft_type
    config["backdoor_settings"]["attack_type"] = args.attack_type
    config["seed"] = args.seed

    # --- 动态生成唯一的输出路径 ---
    model_output_dir = Path("./models") / args.dataset / args.model_name / args.peft_type
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for key in ["backdoor_train_path", "backdoor_test_path"]:
        original_path = Path(config["dataset_details"][key])
        new_path = original_path.with_stem(f"{original_path.stem}_{args.attack_type}")
        config["dataset_details"][key] = str(new_path)

    config["models"]["clean_model_path"] = str(model_output_dir / f"{args.dataset}_clean.pth")
    config["models"]["backdoored_model_path"] = str(
        model_output_dir / f"{args.dataset}_backdoor_{args.attack_type}.pth")
    config["models"]["repaired_model_output_path"] = str(
        model_output_dir / f"{args.dataset}_repaired_{args.attack_type}.pth")
    SEED = config.get("seed", 42)
    set_seed(SEED)
    print(f"SEED: {args.seed}")

    # --- 保存临时配置文件 ---
    temp_config_dir = Path("./config/temp")
    temp_config_dir.mkdir(exist_ok=True)
    temp_config_filename = f"temp_conf_{args.dataset}_{args.model_name}_{args.peft_type}_{args.attack_type}.json"
    temp_config_path = temp_config_dir / temp_config_filename
    with open(temp_config_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"--> 已生成本次运行的临时配置文件: {temp_config_path}")

    python_executable = sys.executable

    # --- 步骤 1: 数据集准备 ---
    run_command([python_executable, "data_generator.py", "-c", str(temp_config_path)])

    # --- 步骤 2: 生成实验所需模型 ---
    clean_model_path = Path(config["models"]["clean_model_path"])
    backdoor_model_path = Path(config["models"]["backdoored_model_path"])
    aux_data_path = Path(config["dataset_details"]["auxiliary_data_path"])  # 获取辅助数据路径

    # 步骤 2a: 使用 auxiliary_model_trainer.py 在辅助数据集上训练干净模型
    if not clean_model_path.is_file():
        run_command([
            python_executable, "auxiliary_model_trainer.py",
            "--conf", str(temp_config_path),
            "--aux_data_path", str(aux_data_path),
            "--output_path", str(clean_model_path)
        ])

    # 步骤 2b: 使用 backdoor_model_generator.py 在被投毒的下游任务数据集上训练后门模型
    if not backdoor_model_path.is_file():
        run_command([
            python_executable, "backdoor_model_generator.py",
            "--conf", str(temp_config_path),
            "--attacker_state", "true",
            "--output_path", str(backdoor_model_path)
        ])

    # --- 步骤 3: 执行SLC防御核心算法 ---
    run_command([python_executable, "slc_defense.py", "-c", str(temp_config_path)])
    files_to_delete = [
        config["models"]["repaired_model_output_path"],
        config["models"]["clean_model_path"]
    ]
    cleanup_files(files_to_delete)
if __name__ == '__main__':
    main()