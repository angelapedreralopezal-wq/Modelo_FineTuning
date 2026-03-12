from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

# 1. Cargamos un dataset sencillo (IMDB: reseñas de cine)

dataset = load_dataset("imdb")

train_dataset = dataset["train"].shuffle(seed=21).select(range(500)) # 500 ejemplos
test_dataset = dataset["test"].shuffle(seed=21).select(range(100))   # 100 ejemplos

# 2. Tokenización (Preparar el texto para el modelo)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# 3. Cargar el modelo pre-entrenado
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# 4. Métrica de evaluación
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)


# 5. Configuración del entrenamiento
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8, # Tamaño pequeño para ordenadores básicos
    num_train_epochs=1,            # Solo una vuelta para probar
    weight_decay=0.01,
)

# 6. Entrenador (Trainer)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

# 7. ¡A entrenar!
print("Iniciando el entrenamiento...")
trainer.train()

model.save_pretrained("./mi_modelo_entrenado") 
tokenizer.save_pretrained("./mi_modelo_entrenado")
