from jlib.classifier import TransferableModel, gen_conv_block, gen_dense_block
from jlib.get_common_voice import get_common_voice_dataset
from tf_keras import optimizers, losses, metrics, layers, models, regularizers
import time
from jlib.jutils import ColorPrinter, Colors
from jlib.trainingconfig import TrainingConfig
from jlib.tprfpr import TPRFPR
import json
import os

cfg = TrainingConfig(
    load_from_disk=False,
    model_name='gwep-sc',
    p_drop = 0.25,
    learning_rate=5e-5,
    l2 = 1e-5,
    train_batch_size=128,
    val_batch_size=3500,
    checkpoint_dir='checkpoints',
    epochs=100,
)

P_DROP = cfg.p_drop
L2 = cfg.l2
BATCH_SIZE = cfg.train_batch_size
VAL_BATCH_SIZE = cfg.val_batch_size
EPOCHS = 100
LEARNING_RATE = cfg.learning_rate
MODEL_NAME = cfg.model_name
CHECKPOINT_DIR = cfg.checkpoint_dir
NEW_MODEL_NAME = 'gwep-cv'

cfg.set_model_name(NEW_MODEL_NAME)

printer = ColorPrinter(color=Colors.BLUE)



# Load datasets (these are unbatched from get_datasets using TFRecords)
start = time.perf_counter()
train, val, test, spec, info = get_common_voice_dataset(recompute=False, save=True, count=False)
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
        
# Load the model using Classifier.from_dir
try:
    model = TransferableModel.from_dir(
        checkpoint_dir=CHECKPOINT_DIR, # Pass the base directory
        model_name=MODEL_NAME,    # Pass the specific model name
        optimizer=optimizers.AdamW(learning_rate=LEARNING_RATE),
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            metrics.SparseCategoricalAccuracy(name='accuracy'),
            TPRFPR(name='0-tpr', metric=TPRFPR.TPR, label=1),
            TPRFPR(name='0-fpr', metric=TPRFPR.FPR, label=1),
            TPRFPR(name='ff-tpr', metric=TPRFPR.TPR, label=0),
            TPRFPR(name='ff-fpr', metric=TPRFPR.FPR, label=0),
            TPRFPR(name='compr', metric=TPRFPR.COMBINED, label=0)
        ],
    )
    printer.print(f"Successfully loaded model '{MODEL_NAME}' from {os.path.join(CHECKPOINT_DIR, MODEL_NAME)}")

except FileNotFoundError as e:
    printer.print(f"Error loading model: {e}", color=Colors.RED)
    printer.print("Cannot continue training from checkpoint. Exiting.")
    exit()
except Exception as e:
    printer.print(f"An unexpected error occurred during model loading: {e}", color=Colors.RED)
    exit()

model.model_name = NEW_MODEL_NAME

for layer in model.model.layers:
    if isinstance(layer, layers.Dropout):
        layer.rate = P_DROP
        printer.print(f"")


def gen_head(in_shape, num_classes=4):
    x = layers.Input(in_shape)
    y = x
    y = layers.Conv2D( # Global Weighted Pooling
            # width, height, channels
            filters=in_shape[2],
            kernel_size=in_shape[0:2],
            padding='valid',
            groups=in_shape[2],
            use_bias=False,
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
            name = "GWeP"
    )(y)
    y = layers.Flatten()(y)
    #y = layers.GlobalAveragePooling2D()(y)
    y = gen_dense_block(
        dense=layers.Dense(
            units=32,
            kernel_regularizer=regularizers.l2(L2),
            name = "Dense0"
        ),
        p_drop=P_DROP,
    )(y)
    
    y = layers.Dense(
        units=num_classes,
        kernel_regularizer=regularizers.l2(L2),
        name = "Output"
    )(y)
    return models.Model(inputs=x, outputs=y, name='Head')

model.replace_head(
    new_head=gen_head(model.backbone.output_shape[1:])
) 
model.freeze_backbone()
model.recompile()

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
        'initial_epoch': 0, # Use determined initial epoch
        'epochs': EPOCHS,
        'use_multiprocessing': True,
        'workers': 16,
        'verbose': 2,
        'max_queue_size': 64,
    },
    callback_kwargs={
        'save_dir': CHECKPOINT_DIR, # Pass the base directory
        'reset_best_met': True, # Keep the best metric from previous training
        'monitor' : 'val_compr'
    }
)

# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    # Prefetching for test set is still useful here if not done in load_datasets
    # If test_ds.cache().prefetch() was added in load_datasets, this can be removed too.
    # Assuming test_ds.prefetch() was added in load_datasets:
    test = test.batch(VAL_BATCH_SIZE)
    test_loss, test_acc = model.model.evaluate(test)
    printer.print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")
