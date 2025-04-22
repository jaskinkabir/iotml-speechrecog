from classifier import Classifier, gen_conv_block, gen_dense_block
# Use the TFRecord version from gen_full_dataset
from gen_full_dataset import get_datasets
from tf_keras import layers, models, optimizers, losses, metrics, ops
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

p_drop = 0.0 # Dropout probability, set to 0.0 for no dropout
def gen_backbone():
    x = layers.Input(shape=input_shape)
    #x = layers.Rescaling(1./float(i16max))(x) # Example if using uint16
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2),
            padding='same',
        ),
        pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=64,
            kernel_size=3,
            strides=(2,2),
            groups=4,
            padding='same',
        ),
        pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2)
        ),
        pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = layers.GlobalAveragePooling2D()(y)
    return models.Model(inputs=x, outputs=y)

def gen_head():
    x = layers.Input()
    y = gen_dense_block(
        units=64,
        activation=layers.ReLU(),
        batch_norm=layers.BatchNormalization(),
        p_drop=p_drop,
    )(x)
    y = layers.Dense(12)(y) # Assuming 12 output classes based on info or label_list
    return models.Model(inputs=x, outputs=y)

model = Classifier(
    backbone=gen_backbone(),
    head=gen_head(),
    # Use SparseCategoricalCrossentropy instance
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    # Use Accuracy instance or string 'accuracy'
    metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    optimizer = optimizers.Adam(learning_rate=0.001),
)

# Batch and prefetch the datasets, assigning the result back
BATCH_SIZE = 256
VAL_BATCH_SIZE = 512 # Can be different from training batch size
train = train.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val = val.batch(VAL_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model.model.summary()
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




