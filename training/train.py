from classifier import Classifier
# Use the TFRecord version from gen_full_dataset
from gen_full_dataset import get_datasets
from tf_keras import layers, models, optimizers, losses, metrics
import tensorflow as tf

# Load datasets (these are unbatched from get_datasets using TFRecords)
train, val, test, spec, info = get_datasets()

if train is None:
    print("Failed to load datasets. Exiting.")
    exit()

# Ensure spec is correctly unpacked if it's a tuple
if isinstance(spec, tuple):
    input_shape = spec[0].shape # Spectrogram shape is the first element
else:
    # Handle cases where spec might not be a tuple (though it should be)
    # This might indicate an issue in how the spec was saved/loaded
    print(f"Warning: Unexpected element_spec format: {spec}")
    # Attempt to get shape assuming it's a TensorSpec directly (less robust)
    try:
        input_shape = spec.shape
    except AttributeError:
        print("Error: Cannot determine input shape from element_spec.")
        exit()

print(f"Input shape for model: {input_shape}")
print(f"Train element spec: {train.element_spec}")
print(f"Validation element spec: {val.element_spec}")


backbone = models.Sequential([
    layers.Input(shape=input_shape),
    # Add a Rescaling layer if spectrograms are uint16 and need normalization
    # layers.Rescaling(1./float(i16max)), # Example if using uint16
    layers.Conv2D(32, 5),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, 5),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D((2, 2)),


    layers.GlobalAveragePooling2D(),
], name="backbone")

head = models.Sequential([
    # Input shape for the head will be the output shape of the backbone's Flatten layer
    layers.Dense(64, activation='relu'),
    layers.Dense(12) # Assuming 12 output classes based on info or label_list
], name="head")

model = Classifier(
    backbone=backbone,
    head=head,
    # Use SparseCategoricalCrossentropy instance
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    # Use Accuracy instance or string 'accuracy'
    metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    optimizer = optimizers.Adam(learning_rate=0.001),
)

# Batch and prefetch the datasets, assigning the result back
BATCH_SIZE = 64
VAL_BATCH_SIZE = 128 # Can be different from training batch size
train = train.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val = val.batch(VAL_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print(f"Batched train dataset spec: {train.element_spec}")
print(f"Batched validation dataset spec: {val.element_spec}")


model.fit(
    fit_kwargs = {
        'x' : train,
        'validation_data' : val,
        'epochs' : 10,
        # Removed empty callbacks list, let Classifier handle defaults if needed
    }
)

# Optional: Evaluate on test set after training
if test is not None:
    print("\nEvaluating on test set...")
    test = test.batch(VAL_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_loss, test_acc = model.evaluate(test)
    print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")




