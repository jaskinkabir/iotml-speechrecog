from jlib.quantized_classifier import QauntizedClassifier
from jlib.get_common_voice import get_common_voice_dataset
from tf_keras import optimizers, losses, metrics
import time
from jlib.jutils import ColorPrinter, Colors
from jlib.trainingconfig import TrainingConfig
from jlib.tprfpr import TPRFPR
import json
import os

cfg = TrainingConfig(
    load_from_disk=True,
    model_name='gwep-cv-quant',
)

P_DROP = cfg.p_drop
L2 = cfg.l2 * 1.1
BATCH_SIZE = cfg.train_batch_size
VAL_BATCH_SIZE = cfg.val_batch_size
EPOCHS = 200
LEARNING_RATE = cfg.learning_rate * 0.1
MODEL_NAME = cfg.model_name
CHECKPOINT_DIR = cfg.checkpoint_dir

printer = ColorPrinter(color=Colors.BLUE)



# Load datasets (these are unbatched from get_datasets using TFRecords)
start = time.perf_counter()
train, val, test, spec, info = get_common_voice_dataset()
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

# --- Determine Initial Epoch ---
initial_epoch = 0 # Default to 0 if history can't be read
history_path = os.path.join(CHECKPOINT_DIR, MODEL_NAME, 'history.json')
if os.path.exists(history_path):
    try:
        with open(history_path, 'r') as f:
            history_data = json.load(f)
            # Check if history has metrics and determine length
            if 'loss' in history_data and isinstance(history_data['loss'], list):
                initial_epoch = len(history_data['loss'])
                printer.print(f"Found history file. Resuming training from epoch {initial_epoch}")
            elif 'accuracy' in history_data and isinstance(history_data['accuracy'], list):
                 initial_epoch = len(history_data['accuracy'])
                 printer.print(f"Found history file (using accuracy). Resuming training from epoch {initial_epoch}")
            else:
                printer.print(f"Warning: History file found but contains no 'loss' or 'accuracy' list. Starting from epoch 0.", color=Colors.YELLOW)
    except json.JSONDecodeError:
        printer.print(f"Warning: Could not decode history file at {history_path}. Starting from epoch 0.", color=Colors.YELLOW)
    except Exception as e:
        printer.print(f"Warning: Error reading history file {history_path}: {e}. Starting from epoch 0.", color=Colors.YELLOW)
else:
    printer.print(f"History file not found at {history_path}. Starting training from epoch 0.")

# Load the model using Classifier.from_dir
try:
    model = QauntizedClassifier.from_quantized_dir(
        checkpoint_dir=CHECKPOINT_DIR, # Pass the base directory
        model_name=MODEL_NAME,    # Pass the specific model name
        optimizer=optimizers.AdamW(learning_rate=LEARNING_RATE),
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            metrics.SparseCategoricalAccuracy(name='accuracy'),
            TPRFPR(name='ff-tpr', metric=TPRFPR.TPR, label=0), # Corrected label to 0
            TPRFPR(name='ff-fpr', metric=TPRFPR.FPR, label=0), # Corrected label to 0
        ],
        p_drop = P_DROP, # Pass dropout rate
    )
    printer.print(f"Successfully loaded model '{MODEL_NAME}' from {os.path.join(CHECKPOINT_DIR, MODEL_NAME)}")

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
        'reset_best_met': False, # Keep the best metric from previous training
    }
)

# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    # Prefetching for test set is still useful here if not done in load_datasets
    # If test_ds.cache().prefetch() was added in load_datasets, this can be removed too.
    # Assuming test_ds.prefetch() was added in load_datasets:
    test = test.batch(VAL_BATCH_SIZE)
    test_loss, test_acc = model.evaluate(test)
    printer.print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")




