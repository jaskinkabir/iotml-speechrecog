from classifier import Classifier, gen_conv_block, gen_dense_block, SaveBestMetCallback # Need SaveBestMetCallback
from gen_full_dataset import get_datasets # Need to load data
from tf_keras import layers, models, optimizers, losses, metrics, regularizers
import tensorflow as tf
import time
import os
from jutils import ColorPrinter, Colors

printer = ColorPrinter(color=Colors.CYAN)

# --- Configuration ---
# Match the original training setup where needed, adjust others for continued training
P_DROP = 0.1 # Keep dropout consistent if needed
L2 = 1e-5    # Keep regularization consistent
BATCH_SIZE = 64
VAL_BATCH_SIZE = 10102 # Or keep original VAL_BATCH_SIZE if preferred
CONTINUED_LEARNING_RATE = 5e-5 # Lower learning rate for fine-tuning
PREVIOUS_EPOCHS = 16 # Number of epochs already trained before this continuation
CONTINUED_EPOCHS = 50 # Number of *additional* epochs to train
MODEL_NAME = 'gradual' # Should match the model being loaded
CHECKPOINT_DIR = 'training/checkpoints'
MODEL_FILENAME = f'{MODEL_NAME}.h5'
BEST_MET_FILENAME = f'best_met_{MODEL_NAME}.txt'
MODEL_LOAD_PATH = os.path.join(CHECKPOINT_DIR, MODEL_FILENAME)

# --- Load Data ---
printer.print("Loading datasets...")
start = time.perf_counter()
# Use the same dataset loading function
train, val, test, spec, info = get_datasets()
end_dataloading = time.perf_counter()
printer.print(f"Dataset loading time: {end_dataloading - start:.2f} seconds")
if train is None:
    printer.print("Failed to load datasets. Exiting.")
    exit()

# Batch the datasets (prefetching/caching is handled in get_datasets)
train = train.batch(BATCH_SIZE)
val = val.batch(VAL_BATCH_SIZE)
if test is not None:
    test = test.batch(VAL_BATCH_SIZE) # Batch test set if it exists

# --- Load Model ---
printer.print(f"Loading model from: {MODEL_LOAD_PATH}")
if not os.path.exists(MODEL_LOAD_PATH):
    printer.print(f"Error: Model file not found at {MODEL_LOAD_PATH}. Exiting.")
    exit()

# Load the entire model saved previously
# Keras should automatically handle standard layers and optimizers.
# If you had custom layers/objects *within* the saved model structure
# (not just the wrapper or callbacks), you'd need custom_objects arg.
loaded_model = models.load_model(MODEL_LOAD_PATH)
printer.print("Model loaded successfully.")

# --- Compile Loaded Model ---
# Re-compile the model. This is necessary to set the potentially new
# learning rate or other optimizer parameters for continued training.
# Keras usually loads the optimizer state, but recompiling ensures
# the configuration is exactly as intended for the next phase.
loaded_model.compile(
    optimizer=optimizers.AdamW(
        learning_rate=CONTINUED_LEARNING_RATE, # Use the potentially lower LR
        weight_decay=L2, # Keep weight decay consistent
    ),
    # Keep the same loss and metrics as original training
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    jit_compile=True, # Keep JIT compile if used before
)
printer.print(f"Model recompiled with LR={CONTINUED_LEARNING_RATE}")

# --- Setup Callback ---
# Use the same callback, it will read the existing best metric value
save_callback = SaveBestMetCallback(
    save_dir=CHECKPOINT_DIR,
    best_met_file=BEST_MET_FILENAME,
    model_file=MODEL_FILENAME, # Continue saving to the same file
    reset_best_met=False # IMPORTANT: Do not reset the best metric
)

# --- Continue Training ---
end_setup = time.perf_counter()
printer.print(f"Model loading and setup time: {end_setup - end_dataloading:.2f} seconds")
printer.print(f"Total Setup time: {end_setup - start:.2f} seconds")
loaded_model.summary(expand_nested=True)

printer.print(f"Continuing training for {CONTINUED_EPOCHS} epochs...")
hist = loaded_model.fit(
    train,
    validation_data=val,
    epochs=CONTINUED_EPOCHS, # Train for the specified additional epochs
    callbacks=[save_callback],
    use_multiprocessing=True, # Keep settings consistent
    workers=16,
    verbose=2,
    max_queue_size=64, # Keep settings consistent
    initial_epoch=PREVIOUS_EPOCHS # Optional: If you know exactly how many epochs ran before
)

# --- Final Evaluation (Optional) ---
if test is not None:
    printer.print("\nEvaluating on test set after continued training...")
    test_loss, test_acc = loaded_model.evaluate(test)
    printer.print(f"Final Test Loss: {test_loss}, Final Test Accuracy: {test_acc}")

printer.print("Training continuation script finished.")