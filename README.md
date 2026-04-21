# 🧠 Text-to-SQL Generation using TinyLlama (QLoRA Fine-Tuning)

---

## 📌 What is this project?

This project fine-tunes a Large Language Model (**TinyLlama-1.1B**) to convert **natural language questions into SQL queries** using the **Spider dataset**.

👉 The model learns:

```
(Natural Language + Database Schema) → SQL Query
```

---

## 🎯 Objective

Build an AI system that can:

- Understand database schemas  
- Interpret natural language queries  
- Generate correct SQL queries  

---

## 🔄 Full Pipeline

```
Spider Dataset → Prompt Formatting → Tokenization → Label Masking → QLoRA Setup → Training → Validation → Save Adapters → Merge Model → Final Model → Hugging Face Deployment
```

---

## 📊 Dataset

- **Spider Dataset (~10K samples)**
- Complex SQL tasks:
  - Joins
  - Aggregations
  - Nested queries

---

## 🧠 Model

- Base: TinyLlama-1.1B-Chat  
- Fine-tuning: **QLoRA (4-bit + LoRA adapters)**  

---

## ⚙️ Key Methods Used

### 1️⃣ QLoRA
- 4-bit quantized model  
- Train only LoRA layers  

---

### 2️⃣ Prompt Formatting

```
### Instruction:
Generate SQL query

### Schema:
<schema>

### Question:
<question>

### Response:
<SQL>
```

---

### 3️⃣ Tokenization
- Padding + truncation  
- Sequence length: 256–512  

---

### 4️⃣ Label Masking (CRITICAL)

```python
label = [-100] * len(input_ids)
```

- Only SQL response contributes to loss  

---

### 5️⃣ Response Alignment
- Exact token matching for SQL  
- Prevents incorrect masking  

---

## 🐞 Debugging & Fixes

### ❌ Loss = 0
- Cause: all labels masked  
- Fix: corrected masking logic  

---

### ❌ NaN Loss
- Cause: unstable gradients / fp16  
- Fix:
  - disabled fp16  
  - reduced learning rate  

---

### ❌ CUDA Error

```python
model.resize_token_embeddings(len(tokenizer))
```

---

## ⚙️ Training Configuration

```python
batch_size = 1
gradient_accumulation = 8
learning_rate = 5e-5
epochs = 3
eval_steps = 50
```

---

## 📈 Training Results

| Step | Training Loss | Validation Loss |
|------|-------------|----------------|
| 50   | 0.4885 | 0.4557 |
| 100  | 0.3700 | 0.3688 |
| 150  | 0.3647 | 0.3207 |
| 200  | 0.3009 | 0.2947 |
| 250  | 0.2772 | 0.2769 |
| 300  | 0.2761 | 0.2624 |
| 350  | 0.2477 | 0.2519 |
| 400  | 0.2462 | 0.2420 |
| 450  | 0.2154 | 0.2338 |
| 500  | 0.2263 | 0.2259 |
| 550  | 0.2008 | 0.2213 |
| 600  | 0.2177 | 0.2161 |
| 650  | 0.2370 | 0.2129 |
| 700  | 0.1974 | 0.2099 |
| 750  | 0.1872 | 0.2075 |
| 800  | 0.2114 | 0.2058 |
| 850  | 0.1977 | 0.2040 |
| 900  | 0.2022 | 0.2032 |
| 950  | 0.1927 | 0.2027 |
| 1000 | 0.2018 | 0.2020 |
| 1050 | 0.2078 | 0.2018 |
| 1100 | 0.2030 | 0.2017 |
| 1150 | 0.1980 | 0.2016 |

---

## ✅ Final Performance

```
Final Validation Loss ≈ 0.2016
```

👉 Indicates:
- Stable training  
- Good generalization  
- Strong performance for a 1.1B model  

---

## 💾 Model Saving Pipeline

### Save LoRA adapters
```python
model.save_pretrained("qlora_model")
```

### Merge LoRA + Base
```python
model = model.merge_and_unload()
```

### Save final model
```python
model.save_pretrained("sql_full_model")
```

---

## ☁️ Deployment

```python
model.push_to_hub("sujalgoyal1/sql-tinyllama")
```

---

## 📥 Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("sujalgoyall/sql-tinyllama")
tokenizer = AutoTokenizer.from_pretrained("sujalgoyall/sql-tinyllama")
```

---

## 🚀 Future Improvements

- Larger models (Mistral / LLaMA)  
- Execution accuracy evaluation  
- Better schema understanding  
- Longer context training  

---

## 🦇 Key Learnings

- Label masking is the most critical step  
- QLoRA enables efficient fine-tuning  
- Debugging is the hardest part of ML  
- Loss ≠ SQL correctness  

---

## 📌 Conclusion

```
Data → Preprocessing → Training → Debugging → Deployment
```

A complete pipeline transforming a general LLM into a **SQL generation system**.

---

## ⭐ Star this repo if you found it useful!
