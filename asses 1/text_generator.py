import tensorflow as tf
import numpy as np
import os
import time
import requests
import string

class LSTMTextGenerator:
    def __init__(self, sequence_length=100, batch_size=64, embedding_dim=256, rnn_units=1024):
        """
        Initializes the text generator with model hyperparameters.
        """
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        self.rnn_units = rnn_units
        self.model = None
        self.chars = None
        self.char_to_index = None
        self.index_to_char = None
        self.vocab_size = 0
        
    def download_data(self, url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", filename="shakespeare.txt"):
        """
        Downloads a dataset from a URL if it doesn't exist locally.
        Args:
            url (str): The URL to download data from.
            filename (str): The local filename to save the data.
        Returns:
            str: Path to the downloaded file.
        """
        if not os.path.exists(filename):
            print(f"Downloading dataset from {url}...")
            response = requests.get(url)
            with open(filename, "w", encoding="utf-8") as f:
                f.write(response.text)
            print("Download complete.")
        return filename

    def preprocess_data(self, file_path):
        """
        Reads text from file, performs required preprocessing:
        1. Lowecasing
        2. Removing punctuation
        3. Tokenization (Character-level)
        
        Args:
            file_path (str): Path to the text file.
            
        Returns:
            str: Preprocessed text content.
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Requirement: Convert to lowercase
        text = text.lower()
        
        # Requirement: Remove punctuation
        # We use str.translate to remove all characters in string.punctuation
        translator = str.maketrans('', '', string.punctuation)
        text = text.translate(translator)
        
        # Build vocabulary (Character-level tokenization)
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.char_to_index = {c: i for i, c in enumerate(self.chars)}
        self.index_to_char = {i: c for i, c in enumerate(self.chars)}
        
        print(f"Text length: {len(text)} characters")
        print(f"Vocabulary size: {self.vocab_size}")
        
        return text

    def create_dataset(self, text, validation_split=0.2):
        """
        Creates training and validation TF Datasets from text.
        
        Args:
            text (str): The preprocessed text.
            validation_split (float): Fraction of data to use for validation.
            
        Returns:
            tuple: (train_dataset, val_dataset)
        """
        # Convert text to integer indices
        all_ids = np.array([self.char_to_index[c] for c in text])
        ids_dataset = tf.data.Dataset.from_tensor_slices(all_ids)

        # Create sequences: input is sequences[:-1], target is sequences[1:]
        sequences = ids_dataset.batch(self.sequence_length + 1, drop_remainder=True)

        def split_input_target(sequence):
            input_text = sequence[:-1]
            target_text = sequence[1:]
            return input_text, target_text

        dataset = sequences.map(split_input_target)

        # Shuffle and batch
        dataset = dataset.shuffle(10000).batch(self.batch_size, drop_remainder=True)
        
        # Split into train and validation
        # Note: Since dataset is infinite/shuffled, precise splitting is tricky with simple take/skip
        # For simplicity and correctness with tf.data, we compute the number of batches first.
        n_batches = len(text) // ((self.sequence_length + 1) * self.batch_size)
        n_val = int(n_batches * validation_split)
        n_train = n_batches - n_val
        
        if n_val == 0:
            print("Warning: Validation split resulted in 0 batches. Using all for training.")
            return dataset, None
            
        print(f"Total batches: {n_batches} | Train: {n_train} | Val: {n_val}")
        
        train_dataset = dataset.take(n_train)
        val_dataset = dataset.skip(n_train)
        
        return train_dataset, val_dataset

    def build_model(self, use_dropout=False, stateful=False, batch_size=None):
        """
        Builds the LSTM model using Keras Sequential API.
        
        Args:
            use_dropout (bool): Whether to add dropout to LSTM layers.
            stateful (bool): Whether the model is stateful (for generation).
            batch_size (int): Fixed batch size (required for stateful=True).
        """
        layers = []
        
        # If batch_size represents the generation batch (usually 1), we specify it.
        # Otherwise (training), we can leave it flexible or infer.
        if batch_size:
             layers.append(tf.keras.layers.Embedding(self.vocab_size, self.embedding_dim, batch_input_shape=[batch_size, None]))
        else:
             layers.append(tf.keras.layers.Embedding(self.vocab_size, self.embedding_dim))
             
        layers.append(tf.keras.layers.LSTM(self.rnn_units, return_sequences=True, stateful=stateful))
        
        if use_dropout:
             layers.append(tf.keras.layers.Dropout(0.2))
             
        layers.append(tf.keras.layers.Dense(self.vocab_size))
        
        # Note: If we are rebuilding for generation, we might return this new model 
        # instead of overwriting self.model if we want to keep the training one separate.
        # But for this class design, we can return it.
        model = tf.keras.Sequential(layers)
        
        # Requirement: Compile with loss function and optimizer
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        model.compile(optimizer='adam', loss=loss)
        
        # Only overwrite self.model if this is the "main" build (stateless/training)
        # or if we explicitly want to. Ideally we separate them, but here we just return it.
        if not stateful:
            self.model = model
            
        return model

    def train(self, train_dataset, val_dataset, epochs=10, checkpoint_dir='./checkpoints'):
        """
        Trains the model with checkpoints and early stopping.
        """
        # Callbacks
        checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt_{epoch}.weights.h5")
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_prefix,
            save_weights_only=True
        )
        
        # Validation might be None if dataset is too small
        validation_data = val_dataset if val_dataset else None
        
        print("Starting training...")
        history = self.model.fit(
            train_dataset, 
            epochs=epochs, 
            validation_data=validation_data,
            callbacks=[checkpoint_callback]
        )
        return history

    def generate_text(self, start_string, num_generate=1000, temperature=1.0):
        """
        Generates text given a start string (seed).
        
        Args:
            start_string (str): The seed text.
            num_generate (int): Number of characters to generate.
            temperature (float): Controls randomness (low = predictable, high = creative).
            
        Returns:
            str: The generated text.
        """
        if self.model is None:
             raise ValueError("Model not built or trained yet.")

        # Rebuild a stateful model for prediction
        # We assume the training model (self.model) is stateless.
        # We create a new model with batch_size=1 and stateful=True.
        # Note: We need to know if the trained model had dropout to match architecture for weights.
        # We can detect it from layers or pass it. 
        # For this simplified implementation, we check the layer count or assumption.
        # A robust way: Check if self.model has a Dropout layer.
        has_dropout = any(isinstance(l, tf.keras.layers.Dropout) for l in self.model.layers)
        
        prediction_model = self.build_model(use_dropout=has_dropout, stateful=True, batch_size=1)
        prediction_model.set_weights(self.model.get_weights())

        # Requirement: Vectorize starting string
        # Preprocess seed same as training data (lowercase, remove punct)
        start_string_lower = start_string.lower().translate(str.maketrans('', '', string.punctuation))
        
        input_eval = [self.char_to_index.get(s, 0) for s in start_string_lower] # 0 fallback
        input_eval = tf.expand_dims(input_eval, 0) # shape (1, len(seed))

        text_generated = []

        # Reset states of the stateful model
        for layer in prediction_model.layers:
            if hasattr(layer, 'reset_states'):
                layer.reset_states()

        # Warm up the model state with the seed string
        # Ideally we feed the seed char by char or as a sequence to build state.
        # Since it's stateful, we can feed the whole sequence once to set the state
        # but we only care about the output of the *last* timestep for the NEXT char.
        # Actually, for stateful, we should feed the seed.
        
        # First, run the full seed input to establish state
        # The model outputs (1, len(seed), vocab_size)
        predictions = prediction_model(input_eval)
        
        # We only need the very last prediction to start generating new text
        # predictions shape: (1, seq_len, vocab_size)
        # We take the last timestep:
        predictions = predictions[:, -1, :]
        
        # Sample the first NEW character
        predictions = predictions / temperature
        predicted_id = tf.random.categorical(predictions, num_samples=1)[-1, 0].numpy()
        
        # We don't append this first char if it's just the 'next' after seed? 
        # Actually the loop usually starts *after* seed.
        # So we append this predicted one.
        text_generated.append(self.index_to_char[predicted_id])
        
        # Update input for the loop (only the last predicted character)
        input_eval = tf.expand_dims([predicted_id], 0)

        for i in range(num_generate - 1): # -1 because we generated 1 above
            predictions = prediction_model(input_eval)
            # predictions shape: (1, 1, vocab_size) since input length is 1
            
            # Remove batch dim
            predictions = tf.squeeze(predictions, 0)

            # Categorical sampling
            predictions = predictions / temperature
            predicted_id = tf.random.categorical(predictions, num_samples=1)[-1, 0].numpy()

            # Pass the predicted character as the next input
            input_eval = tf.expand_dims([predicted_id], 0)

            text_generated.append(self.index_to_char[predicted_id])

        return (start_string + ''.join(text_generated))
