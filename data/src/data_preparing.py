from datasets import load_dataset, interleave_datasets, concatenate_datasets
from huggingface_hub import hf_hub_download

fpath="/content/gdrive/MyDrive/news_clean.jsonl"

base = load_dataset("talgatzh/xsum-kk3", split="train[:100000]", verification_mode="no_checks")
extra = load_dataset("json", data_files=fpath, split="train")


# Стандартизируем поля (если нужно) и помечаем источник
base = base.add_column("source", ["base"] * len(base))
# extra уже source="extra"

# Стриминговое смешивание 80/20 — без дублирования:
mixed = interleave_datasets(
    [base, extra],
    probabilities=[0.8,0.2],
    seed=42

)


# Разделяем на train/val стратифицированно:
val_size = 0.01
cut = int((1 - val_size) * len(mixed))



split_dataset = mixed.train_test_split(test_size=0.01, seed=42)
train_dataset = split_dataset["train"]
print(len(train_dataset))
val_dataset = split_dataset["test"]
print(len(val_dataset))
