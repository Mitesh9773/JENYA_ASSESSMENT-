import os
import tensorflow as tf
from text_generator import LSTMTextGenerator

def main():
    print("=== Interview Task: LSTM Text Generator ===")
    
    # Initialize Generator
    generator = LSTMTextGenerator(sequence_length=100, batch_size=64, embedding_dim=256, rnn_units=1024)
    
    # 1. Dataset Loading and Preprocessing
    print("\n--- Phase 1: Data Preparation ---")
    data_path = generator.download_data()
    text = generator.preprocess_data(data_path)
    train_ds, val_ds = generator.create_dataset(text, validation_split=0.1) # 10% validation
    
    # 2. Model Design & 3. Training
    print("\n--- Phase 2: Model Training (Primary) ---")
    generator.build_model(use_dropout=False)
    
    # For demonstration/interview time limit, we train for just 1-2 epochs. 
    # In a real scenario, this would be higher (e.g., 20-30).
    EPOCHS = 2 
    history = generator.train(train_ds, val_ds, epochs=EPOCHS, checkpoint_dir='./checkpoints/primary')
    
    # 4. Text Generation
    print("\n--- Phase 3: Text Generation ---")
    seeds = ["To always be", "The king said", "What is love"]
    
    print("\nGenerating text samples:")
    for seed in seeds:
        print(f"\nSeed: '{seed}'")
        generated_text = generator.generate_text(seed, num_generate=200, temperature=0.8)
        print(f"Output: {generated_text}...")

    # Bonus: Experiment with architecture
    print("\n--- Phase 4: BONUS - Architecture Experiment ---")
    print("Testing model with Dropout regularization...")
    
    # Re-initialize to clear state
    generator_bonus = LSTMTextGenerator()
    # Re-process/load (fast since mostly in memory/disk)
    # We can reuse the dataset objects from above!
    
    generator_bonus.vocab_size = generator.vocab_size
    generator_bonus.char_to_index = generator.char_to_index
    generator_bonus.index_to_char = generator.index_to_char
    
    # Build with dropout
    generator_bonus.build_model(use_dropout=True)
    
    # Train briefly to show it works
    generator_bonus.train(train_ds, val_ds, epochs=1, checkpoint_dir='./checkpoints/bonus')
    
    print("\nBonus Generation (Dropout Model):")
    seed = "To always be"
    gen_bonus = generator_bonus.generate_text(seed, num_generate=200)
    print(f"Output: {gen_bonus}...")
    
    print("\n=== Task Complete ===")

if __name__ == "__main__":
    main()
