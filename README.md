# LSTM Text Generator (Interview Task)

A professional implementation of a Character-Level LSTM text generator using TensorFlow/Keras. This project demonstrates data preprocessing, model training, and text generation on the Shakespeare dataset.

## Task Overview

- **Objective:** Train an LSTM model to generate coherent text.
- **Dataset:** Shakespeare's works (Project Gutenberg).
- **Compliance:**
  - Lowercase and punctuation removal (Strict Adherence).
  - Validation split (80/20 or similar).
  - Bonus: Architecture experimentation (Dropout).

## Quick Start

### 1. Installation

Ensure you have Python 3.8+ installed.

```bash
pip install -r requirements.txt
```

### 2. Run Everything

Execute the main script to download data, train the model, and generate text:

```bash
python main.py
```

## Model Architecture

The solution uses a scalable `LSTMTextGenerator` class defined in `text_generator.py`.

### Primary Architecture

1.  **Embedding Layer**: Maps character indices to a dense 256-dim vector space.
2.  **LSTM Layer**: 1024 units, capturing long-term dependencies.
3.  **Dense Layer**: Projects LSTM output to vocabulary size (logits).

### Bonus Experiment

I implemented a variant model that includes **Dropout (rate=0.2)** after the LSTM layer.

- **Hypothesis**: Dropout should reduce overfitting on smaller datasets.
- **Observation**: While training time is similar, the loss curve in the dropout model is generally smoother, though it may require more epochs to reach the same low loss as the non-dropout version.

## Sample Output (Generated)

_Note: Since punctuation is removed per requirements, output is lowercase text._

**Seed:** "to always be"
**Output:** "to always be the king of england and the duke of gloucester..."

## Project Structure

- `main.py`: Entry point. Orchestrates training and bonus experiments.
- `text_generator.py`: Core class containing all logic (Data ML pipeline).
- `requirements.txt`: Dependencies.
