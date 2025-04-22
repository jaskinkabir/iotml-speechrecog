import tensorflow_datasets as tfds
import tensorflow as tf

import tf_keras
import numpy as np
import os
import pathlib
import glob
import random
import pickle
from enum import Enum
from tqdm import tqdm
import time
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op 
i16min = -2**15
i16max = 2**15 - 1

scale_to_int16 = lambda x: tf.cast(0.5*x*(i16max-i16min), tf.int16)


def download_datasets(data_dir='data/speech_commands'):
    """
    Download and load the speech commands dataset.
    """
    kwargs = {
        'name': 'speech_commands',
        'data_dir': data_dir,
        'as_supervised': True,
        'with_info': True,
    }
    
    train, info = tfds.load(split='train', **kwargs)
    val, _ = tfds.load(split='validation', **kwargs)
    test, _ = tfds.load(split='test', **kwargs)
    return train, val, test, info

def convert_to_specs(
    dataset: tf.data.Dataset,
    wav_len=16000,
    fsamp = 16000,
    n_channels = 32,
    window_size_ms = 64,
    window_stride_ms = 48,
    noise_levels = [0.05, 0.1, 0.15, 0.2, 0.25, .1, .1, .1]

):
    # Remove unused cast: tf.cast(0.5*noise_levels*(i16max-i16min), tf.int16)
    _zero_pad = lambda x: tf.pad(x, [[0, wav_len - tf.shape(x)[0]]], mode='CONSTANT')
    dataset = dataset.map(lambda x, y: (_zero_pad(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    print("Finished Padding")
    if noise_levels is not None:
        # Filter dataset for augmentation (labels < 10)
        # Note: We apply augmentation within _augment_sample based on the label,
        # so filtering the entire dataset beforehand isn't strictly necessary,
        # but flat_map requires a consistent return type structure.
        # We will apply flat_map to the whole dataset and handle the conditional logic inside.
        # noisy_ds = dataset.filter(lambda x, y: tf.less(y, 10), num_parallel_calls=tf.data.AUTOTUNE) # Removed this filter

        # Convert noise levels list to a TensorFlow constant
        noise_levels_tf = tf.constant(noise_levels, dtype=tf.float32)
        num_noise_levels = tf.shape(noise_levels_tf)[0] # Use tf.shape for dynamic size

        def _augment_sample(x, y):
            # x is int16, y is int64
            if tf.less(y, 10): # Check the label condition
                # Keep original sample (expand dims for concatenation)
                original_x = tf.expand_dims(x, 0) # Shape: [1, wav_len], dtype=int16
                original_y = tf.expand_dims(y, 0) # Shape: [1]

                # --- Generate and scale noise ---
                # Generate noise in float32
                random_noise = tf.random.normal(shape=[num_noise_levels, wav_len], dtype=tf.float32)
                # Calculate noise magnitude based on levels and int16 max value
                noise_magnitude = tf.reshape(noise_levels_tf, [num_noise_levels, 1]) * tf.cast(i16max, tf.float32)
                # Scale the random noise
                scaled_noise_float = random_noise * noise_magnitude
                # Cast scaled noise to int16
                scaled_noise_int16 = tf.cast(scaled_noise_float, tf.int16) # Shape: [N, wav_len]

                # --- Add noise safely ---
                # Cast original audio and noise to int32 for safe addition
                original_x_int32 = tf.cast(original_x, tf.int32)       # Shape: [1, wav_len]
                scaled_noise_int32 = tf.cast(scaled_noise_int16, tf.int32) # Shape: [N, wav_len]
                # Add using broadcasting: [1, wav_len] + [N, wav_len] -> [N, wav_len]
                noisy_x_int32 = original_x_int32 + scaled_noise_int32
                # Clip the result to the int16 range
                noisy_x_clipped_int32 = tf.clip_by_value(noisy_x_int32, i16min, i16max)
                # Cast back to int16
                noisy_x = tf.cast(noisy_x_clipped_int32, tf.int16) # Shape: [N, wav_len]

                # Repeat the original label for all noisy versions
                noisy_y = tf.repeat(y, repeats=num_noise_levels) # Shape: [N]

                # Combine original (int16) and noisy versions (int16)
                all_x = tf.concat([original_x, noisy_x], axis=0) # Shape: [1 + N, wav_len], dtype=int16
                all_y = tf.concat([original_y, noisy_y], axis=0) # Shape: [1 + N]

                # Return a dataset from the combined tensors
                return tf.data.Dataset.from_tensor_slices((all_x, all_y))
            else:
                # Label >= 10, return a dataset with only the original sample
                # Ensure consistent shape and type (expand dims)
                # Original x is already int16
                return tf.data.Dataset.from_tensors((x, y))

        # Apply flat_map to the entire dataset
        augmented_ds = dataset.flat_map(_augment_sample)
    else:
        augmented_ds = dataset
        # If noise_levels can be None, ensure the structure matches the output of flat_map.
        # The flat_map output has elements like (TensorShape([16000]), TensorShape([]))
        # The original dataset has elements like (TensorShape([None]), TensorShape([])) after padding.
        # The padded dataset before flat_map has (TensorShape([16000]), TensorShape([])).
        # So the structure is consistent.

    # Define the spectrogram function
    # It takes an int16 waveform of fixed length (wav_len)
    print("Finished Augmentation")
    def _get_spectrogram(waveform):
        # Convert waveform to spectrogram
        spectrogram: tf.Tensor = audio_microfrontend_op.audio_microfrontend(
            audio=waveform,
            sample_rate=fsamp,
            num_channels=n_channels,
            window_size=window_size_ms,
            window_step=window_stride_ms,
        )
        #spectrogram = tf.expand_dims(spectrogram, axis=) # Add a channel dimension if needed
        # Output shape will be [time_steps, n_channels] (e.g., [20, 32])
        return spectrogram
    
    specs = []
    labels = []
    ds_iter = iter(augmented_ds)
    for wav, label in tqdm(
        ds_iter,
        desc ="Converting to spectrograms",
        unit=" samples"
    ):
        # Convert the waveform to a spectrogram
        spec = _get_spectrogram(wav)
        # Store the spectrogram and label in the tensors
        specs.append(spec)
        labels.append(label)
    return tf.data.Dataset.from_tensor_slices((specs, labels))

def save_datasets(
    train_ds,
    val_ds,
    test_ds,
    element_spec,
    info,
    save_dir='data/speech_commands_processed',
):
    """Saves the processed datasets and element spec."""
    print(f"\nSaving datasets to {save_dir}...")
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)

    train_save_path = os.path.join(save_dir, 'train')
    val_save_path = os.path.join(save_dir, 'val')
    test_save_path = os.path.join(save_dir, 'test')
    spec_save_path = os.path.join(save_dir, 'element_spec.pkl')
    info_save_path = os.path.join(save_dir, 'info.pkl')

    print(f"Saving training dataset to {train_save_path}...")
    tf.data.Dataset.save(train_ds, train_save_path)
    print(f"Saving validation dataset to {val_save_path}...")
    tf.data.Dataset.save(val_ds, val_save_path)
    print(f"Saving test dataset to {test_save_path}...")
    tf.data.Dataset.save(test_ds, test_save_path)

    print(f"Saving element spec to {spec_save_path}...")
    with open(spec_save_path, 'wb') as f:
        pickle.dump(element_spec, f)
    
    print(f"Saving dataset info to {info_save_path}...")
    with open(info_save_path, 'wb') as f:
        pickle.dump(info, f)
    
    
    
    print("Saved successfully.")

def load_datasets(save_dir): # Keep batch_size param for potential future use, but don't apply it here
    """Loads preprocessed datasets from disk. Datasets are returned unbatched."""
    print(f"\nLoading processed datasets from {save_dir}...")
    t_start = time.time()

    train_save_path = os.path.join(save_dir, 'train')
    val_save_path = os.path.join(save_dir, 'val')
    test_save_path = os.path.join(save_dir, 'test')
    spec_save_path = os.path.join(save_dir, 'element_spec.pkl')
    info_save_path = os.path.join(save_dir, 'info.pkl')

    if not all(os.path.exists(p) for p in [train_save_path, val_save_path, test_save_path, spec_save_path, info_save_path]):
        print("Error: Not all required dataset files/spec file found.")
        return None, None, None, None, None
    # Load dataset info
    try:
        with open(info_save_path, 'rb') as f:
            info = pickle.load(f)
        print("Loaded dataset info from pickle.")
    except Exception as e:
        print(f"Warning: Error loading dataset info from pickle: {e}")
        info = None
    # Load element spec separately (for return value, not for loading)
    loaded_spec = None
    try:
        with open(spec_save_path, 'rb') as f:
            loaded_spec = pickle.load(f)
        print("Loaded element spec from pickle.")
    except Exception as e:
        print(f"Warning: Error loading element spec from pickle: {e}")
        # Continue loading datasets, TF might infer the spec

    # Load datasets without explicitly passing the pickled spec
    try:
        print("Loading training dataset...")
        # Let TF infer the spec from saved data
        train_ds = tf.data.Dataset.load(train_save_path)
        print("Loading validation dataset...")
        val_ds = tf.data.Dataset.load(val_save_path)
        print("Loading test dataset...")
        test_ds = tf.data.Dataset.load(test_save_path)
        print("Datasets loaded successfully.")
        # Verify the inferred spec if the pickled one was loaded
        if loaded_spec and train_ds.element_spec != loaded_spec:
             print("Warning: Inferred element spec differs from pickled spec.")
             print(f"  Inferred: {train_ds.element_spec}")
             print(f"  Pickled:  {loaded_spec}")
             # Use the inferred spec from the loaded dataset as it's more likely correct
             loaded_spec = train_ds.element_spec

    except Exception as e:
        print(f"Error loading datasets: {e}")
        return None, None, None, None, None

    # Apply post-loading transformations (shuffling, prefetching)
    # Shuffling should generally be done before batching
    # Apply shuffling here as it operates on individual elements
    print("Shuffling loaded datasets...")
    train_ds = train_ds.shuffle(10000) # Adjust buffer size as needed
    val_ds = val_ds.shuffle(1000)   # Adjust buffer size as needed


    t_end = time.time()
    print(f"Dataset loading and preparation (excluding batching) finished in {t_end - t_start:.2f} seconds.")

    # Return the loaded, shuffled, prefetched but UNBATCHED datasets and the spec
    return train_ds, val_ds, test_ds, loaded_spec, info

def get_datasets(
    download_dir='data/speech_commands',
    save_dir='data/speech_commands_processed',
    wav_len=16000,
    fsamp = 16000,
    n_channels = 32,
    window_size_ms = 64,
    window_stride_ms = 48,
    noise_levels = [0.05, 0.1, 0.15, 0.2, 0.25, .1, .1, .1]   
):
    """
    Get the datasets, either by downloading or loading from disk.
    """
    train, val, test, spec, info = load_datasets(save_dir)
    if train is None or val is None or test is None:
        print("Datasets not found or loading failed. Downloading new datasets...")
        
        train, val, test, info = download_datasets(data_dir=download_dir)
        # Convert to spectrograms
        train = convert_to_specs(train, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms, noise_levels)
        val = convert_to_specs(val, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms)
        test = convert_to_specs(test, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms)
        # Save the datasets
        save_datasets(train, val, test, train.element_spec, info, save_dir)
        print("Datasets downloaded and saved successfully.")
        return train, val, test, train.element_spec, info
    else:
        print("Datasets loaded successfully from disk.")
        return train, val, test, spec, info
    

train, val, test, spec, info = get_datasets()


for spec, label in train.take(1):
    print(f"Spec shape: {spec.shape}, Label: {label.numpy()}")
    # Check the shape of the spectrogram and label
    # Check the dtype of the spectrogram
    print(f"Spectrogram dtype: {spec.dtype}")
    # Check the range of values in the spectrogram
    print(f"Spectrogram min: {tf.reduce_min(spec).numpy()}, max: {tf.reduce_max(spec).numpy()}")