# ==============================
# SCRIPT PARA DATASET skincare_products_clean.csv
# ==============================

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import evaluate

# 1️⃣ CARGAR DATASET DE PRODUCTOS DE CUIDADO DE LA PIEL
products = pd.read_csv("skincare_products_clean.csv")

print("Primeras filas del dataset de productos:")
print(products.head())
print("\nInformación del dataset:")
print(products.info())

# 2️⃣ PREPARAR TEXTOS Y ETIQUETAS
# Usaremos el nombre del producto como "texto" y el tipo como etiqueta.
df = products[["product_name", "product_type"]].dropna()
# Solo tomar hasta 1000 registros para acelerar la prueba
if len(df) > 1000:
    df = df.sample(n=1000, random_state=42)

# factorizar categorías a enteros
df["label"], uniques = pd.factorize(df["product_type"])
print(f"\nClases encontradas ({len(uniques)}): {list(uniques)}")
df = df[["product_name", "label"]]
print(f"\nShape del dataset limpio: {df.shape}")
print(df.head())

# 3️⃣ CONVERTIR A HUGGINGFACE DATASET Y SPLIT
hf_dataset = Dataset.from_pandas(df)
hf_dataset = hf_dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = hf_dataset["train"]
test_dataset = hf_dataset["test"]

# 4️⃣ TOKENIZACIÓN
model_name = "distilbert-base-uncased"  # cambio de modelo
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["product_name"], padding=True, truncation=True)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
test_dataset = test_dataset.rename_column("label", "labels")

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# 5️⃣ MODELO
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(uniques))

# 6️⃣ MÉTRICAS
accuracy = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return accuracy.compute(predictions=predictions, references=labels)

# 7️⃣ ARGUMENTOS DE ENTRENAMIENTO (parámetros actualizados)
training_args = TrainingArguments(
    output_dir="./results_skincare",
    eval_strategy="epoch",
    learning_rate=3e-5,            # tasa de aprendizaje menor
    per_device_train_batch_size=8,  # batch más grande
    num_train_epochs=5,             # más épocas
    weight_decay=0.0,               # sin decay
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=100,
)

# 8️⃣ TRAINER
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# 9️⃣ ENTRENAR
trainer.train()

#  🔟 EVALUAR EN TEST
metrics = trainer.evaluate()
print("\nResultados finales:", metrics)
