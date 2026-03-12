# ==============================
# IMPORTAR LIBRERÍAS
# ==============================
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import evaluate

# DATASET 1 - reviews.csv

# Cargar el dataset
reviews = pd.read_csv("reviews.csv")
print("Primeras filas del dataset de reviews:")
print(reviews.head())
print("\nInformación del dataset:")
print(reviews.info())

# Seleccionamos solo las columnas relevantes y limpiamos los datos
df1 = reviews[["review_text", "is_recommended"]].dropna()
df1["label"] = df1["is_recommended"].astype(int)
df1 = df1[["review_text", "label"]]

# tomar sólo 1000 registros para acelerar
df1 = df1.sample(n=1000, random_state=42)

print(f"\nShape del dataset limpio: {df1.shape}")
print(df1.head())

# Convertir a Hugging Face Dataset
dataset1 = Dataset.from_pandas(df1)
dataset1 = dataset1.train_test_split(test_size=0.2, seed=42)
train_dataset1 = dataset1["train"]
test_dataset1 = dataset1["test"]

# Tokenización
tokenizer1 = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_func1(examples):
    return tokenizer1(examples["review_text"], padding="max_length", truncation=True)

tokenized_train1 = train_dataset1.map(tokenize_func1, batched=True)
tokenized_test1 = test_dataset1.map(tokenize_func1, batched=True)

# Cargar modelo pre-entrenado
model1 = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Métrica de evaluación
metric1 = evaluate.load("accuracy")

def compute_metrics1(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric1.compute(predictions=predictions, references=labels)

# Configuración del entrenamiento
t_args1 = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
)

# Entrenar modelo
trainer1 = Trainer(
    model=model1,
    args=t_args1,
    train_dataset=tokenized_train1,
    eval_dataset=tokenized_test1,
    compute_metrics=compute_metrics1,
)

print("Iniciando el entrenamiento del dataset1...")
trainer1.train()

# Evaluación dataset1
metrics1 = trainer1.evaluate()
print("\nAccuracy dataset1:", metrics1.get('eval_accuracy'))

# DATASET 2 - skincare_products_clean.csv

# Cargar el dataset
products = pd.read_csv("skincare_products_clean.csv")

print("Primeras filas del dataset de productos:")
print(products.head())
print("\nInformación del dataset:")
print(products.info())

# Seleccionamos solo las columnas relevantes y limpiamos los datos
df = products[["product_name", "product_type"]].dropna()

# factorizar categorías a enteros
df["label"], uniques = pd.factorize(df["product_type"])
print(f"\nClases encontradas ({len(uniques)}): {list(uniques)}")
df = df[["product_name", "label"]]
print(f"\nShape del dataset limpio: {df.shape}")
print(df.head())

# Convertir a Hugging Face Dataset
dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

train_dataset = dataset["train"]
test_dataset = dataset["test"]

# Tokenización
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["product_name"], padding="max_length", truncation=True)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# Cargar modelo pre-entrenado
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(uniques)
)

# Métrica de evaluación
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# Configuración del entrenamiento
training_args = TrainingArguments(
    output_dir="./results_skincare",
    eval_strategy="epoch",
    learning_rate=1e-5, # más tasa de aprendizaje
    per_device_train_batch_size=8,
    num_train_epochs=5, # más épocas
    weight_decay=0.01,
)

# Entrenar modelo
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

print("Iniciando el entrenamiento...")
trainer.train()

# Evaluación dataset2
metrics2 = trainer.evaluate()
print("\nAccuracy dataset2:", metrics2.get('eval_accuracy'))

