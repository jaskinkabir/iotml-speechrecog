from classifier import Classifier, gen_conv_block, gen_dense_block, SaveBestMetCallback
# Use the TFRecord version from gen_full_dataset
from gen_full_dataset import get_datasets
from tf_keras import layers, models, optimizers, losses, metrics, regularizers
import tensorflow as tf
import time
from jutils import ColorPrinter, Colors
import json
import os
import pathlib


printer = ColorPrinter(color=Colors.BLUE)



# Load datasets (these are unbatched from get_datasets using TFRecords)
start = time.perf_counter()
train, val, test, spec, info = get_datasets()
end_dataloading = time.perf_counter()
printer.print(f"Dataset loading time: {end_dataloading - start:.2f} seconds")
if train is None:
    printer.print("Failed to load datasets. Exiting.")
    exit()

# Ensure spec is correctly unpacked if it's a tuple
if isinstance(spec, tuple):
    input_shape = spec[0].shape # Spectrogram shape is the first element
else:
    # Handle cases where spec might not be a tuple (though it should be)
    # This might indicate an issue in how the spec was saved/loaded
    printer.print(f"Warning: Unexpected element_spec format: {spec}")
    # Attempt to get shape assuming it's a TensorSpec directly (less robust)
    try:
        input_shape = spec.shape
    except AttributeError:
        printer.print("Error: Cannot determine input shape from element_spec.")
        exit()

# printer.print(f"Input shape for model: {input_shape}")
# printer.print(f"Train element spec: {train.element_spec}")
# printer.print(f"Validation element spec: {val.element_spec}")

P_DROP = 0.1
L2 = 1e-5
BATCH_SIZE = 64
VAL_BATCH_SIZE = 10102 # Entire Dataset
LEARNING_RATE = 5e-4
STOP_EPOCH = 0
EPOCHS = 50
MODEL_NAME = 'gradual'
CHECKPOINT_DIR = 'training/checkpoints' # Base directory for all checkpoints

# Load the model using Classifier.from_dir
try:
    model = Classifier.from_dir(
        model_dir=CHECKPOINT_DIR, # Pass the base directory
        model_name=MODEL_NAME,    # Pass the specific model name
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            metrics.SparseCategoricalAccuracy(name='accuracy'),
            metrics.SparseCategoricalCrossentropy(name='loss'),
        ],
    )
    printer.print(f"Successfully loaded model '{MODEL_NAME}' from {os.path.join(CHECKPOINT_DIR, MODEL_NAME)}")
    # Determine initial epoch if necessary, e.g., by loading history.json
    # history_path = os.path.join(CHECKPOINT_DIR, MODEL_NAME, 'history.json')
    # if os.path.exists(history_path):
    #     with open(history_path, 'r') as f:
    #         existing_history = json.load(f)
    #         # Assuming history keys are lists of metrics per epoch
    #         initial_epoch = len(existing_history.get('loss', []))
    #         printer.print(f"Resuming training from epoch {initial_epoch}")
    # else:
    #     initial_epoch = 0 # Start from scratch if no history found
    # For simplicity, using STOP_EPOCH as initial_epoch for now as per original logic
    initial_epoch = STOP_EPOCH


except FileNotFoundError as e:
    printer.print(f"Error loading model: {e}", color=Colors.RED)
    printer.print("Cannot continue training from checkpoint. Exiting.")
    exit()
except Exception as e:
    printer.print(f"An unexpected error occurred during model loading: {e}", color=Colors.RED)
    exit()


# Compile the loaded model (already done in from_dir and __init__)
# model.model.compile(...) # Not needed if compile is handled within Classifier

# Batch the datasets, assigning the result back
# Caching and prefetching are now handled in load_datasets
train = train.batch(BATCH_SIZE)
val = val.batch(VAL_BATCH_SIZE)


end_setup = time.perf_counter()
printer.print(f"Model setup time: {end_setup - end_dataloading:.2f} seconds")
printer.print(f"Total Setup time: {end_setup - start:.2f} seconds")
model.model.summary(expand_nested=True)
hist = model.fit(
    fit_kwargs={
        'x': train,
        'validation_data': val,
        'initial_epoch': initial_epoch, # Use determined initial epoch
        'epochs': EPOCHS,
        'use_multiprocessing': True,
        'workers': 16,
        'verbose': 2,
        'max_queue_size': 64,
    },
    callback_kwargs={
        'save_dir': CHECKPOINT_DIR, # Pass the base directory
        'model_name': MODEL_NAME,   # Pass the model name for the callback
        'reset_best_met': False, # Keep the best metric from previous training
    }
)

history = hist.history

# Load existing history if it exists and append new history
save_subdir = os.path.join(CHECKPOINT_DIR, MODEL_NAME)
history_path = os.path.join(save_subdir, 'history.json')
full_history = {}

try:
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            full_history = json.load(f)
            # Ensure keys exist and are lists before extending
            for key, value in history.items():
                if key in full_history and isinstance(full_history[key], list):
                    full_history[key].extend(value)
                else:
                    full_history[key] = value # Initialize if key missing or not a list
    else:
        full_history = history # Use new history if file doesn't exist
except json.JSONDecodeError:
    printer.print(f"Warning: Could not decode existing history file at {history_path}. Overwriting.", color=Colors.YELLOW)
    full_history = history
except Exception as e:
    printer.print(f"Warning: Error reading history file {history_path}: {e}. Overwriting.", color=Colors.YELLOW)
    full_history = history


# Save the combined history
pathlib.Path(save_subdir).mkdir(parents=True, exist_ok=True) # Ensure dir exists
with open(history_path, 'w') as f:
    json.dump(full_history, f, indent=4)
printer.print(f"Training history saved to {history_path}")


# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    # Prefetching for test set is still useful here if not done in load_datasets
    # If test_ds.cache().prefetch() was added in load_datasets, this can be removed too.
    # Assuming test_ds.prefetch() was added in load_datasets:
    test = test.batch(VAL_BATCH_SIZE)
    test_loss, test_acc = model.evaluate(test)
    printer.print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")




