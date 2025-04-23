import tensorflow_datasets as tfds
import tensorflow as tf
import concurrent.futures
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
from jutils import ColorPrinter, Colors
printer = ColorPrinter(Colors.GREEN)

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
    noise_levels = [0.05, 0.1, 0.15, 0.2, 0.25, .1, .1, .1],
    max_label = 9,
):
    # --- Clipping and Padding ---
    def clip_and_pad(waveform, label):
        # Ensure waveform is 1D
        waveform = tf.ensure_shape(waveform, [None])
        # Clip to max length
        waveform = waveform[:wav_len]
        # Calculate padding
        pad_len = wav_len - tf.shape(waveform)[0]
        # Apply zero padding
        zero_padding = tf.zeros([pad_len], dtype=waveform.dtype)
        padded_waveform = tf.concat([waveform, zero_padding], 0)
        # Ensure final shape is exactly wav_len
        padded_waveform = tf.ensure_shape(padded_waveform, [wav_len])
        return padded_waveform, label

    # Apply clipping and padding
    dataset = dataset.map(clip_and_pad, num_parallel_calls=tf.data.AUTOTUNE)
    printer.print("Finished Clipping and Padding")
    printer.print("Finished Padding")

    # --- Augmentation ---
    if noise_levels is not None:
        noise_levels_tf = tf.constant(noise_levels, dtype=tf.float32)
        num_noise_levels = tf.shape(noise_levels_tf)[0]

        def _augment_sample(x, y):
            # x shape [wav_len], y shape []
            if tf.less(y, max_label+1):
                # ... (augmentation logic as before) ...
                original_x = tf.expand_dims(x, 0)
                original_y = tf.expand_dims(y, 0)
                random_noise = tf.random.normal(shape=[num_noise_levels, wav_len], dtype=tf.float32)
                noise_magnitude = tf.reshape(noise_levels_tf, [num_noise_levels, 1]) * tf.cast(i16max, tf.float32)
                scaled_noise_float = random_noise * noise_magnitude
                scaled_noise_int16 = tf.cast(scaled_noise_float, tf.int16)
                original_x_int32 = tf.cast(original_x, tf.int32)
                scaled_noise_int32 = tf.cast(scaled_noise_int16, tf.int32)
                noisy_x_int32 = original_x_int32 + scaled_noise_int32
                noisy_x_clipped_int32 = tf.clip_by_value(noisy_x_int32, i16min, i16max)
                noisy_x = tf.cast(noisy_x_clipped_int32, tf.int16)
                noisy_y = tf.repeat(y, repeats=num_noise_levels)
                all_x = tf.concat([original_x, noisy_x], axis=0)
                all_y = tf.concat([original_y, noisy_y], axis=0)
                # Returns dataset with elements: (TensorShape([wav_len]), TensorShape([]))
                return tf.data.Dataset.from_tensor_slices((all_x, all_y))
            else:
                # Returns dataset with elements: (TensorShape([wav_len]), TensorShape([]))
                return tf.data.Dataset.from_tensors((x, y))


        # Apply flat_map with the output signature
        augmented_ds = dataset.flat_map(_augment_sample)
        printer.print("Finished Augmentation")
    else:
        augmented_ds = dataset
        printer.print("Skipped Augmentation")

    # --- Spectrogram Generation using map ---
    def _get_spectrogram(waveform):
        # Waveform shape is expected to be [wav_len]
        spectrogram: tf.Tensor = audio_microfrontend_op.audio_microfrontend(
            audio=waveform,
            sample_rate=fsamp,
            num_channels=n_channels,
            window_size=window_size_ms,
            window_step=window_stride_ms,
        )
        # Output shape [time_steps, n_channels]
        return spectrogram

    printer.print("Starting spectrogram conversion using tf.data.Dataset.map...")
    def map_fn(waveform, label):
        # waveform shape [wav_len], label shape []
        spectrogram = _get_spectrogram(waveform)
        # Add channel dimension
        spectrogram = tf.expand_dims(spectrogram, axis=-1) # Shape: [time_steps, n_channels, 1]
        return spectrogram, label


    spec_ds = augmented_ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)

    printer.print("Finished spectrogram conversion pipeline setup.")
    # The actual computation happens lazily when the dataset is iterated or saved.
    return spec_ds

def save_datasets(
    train_ds,
    val_ds,
    test_ds,
    element_spec,
    info,
    save_dir='data/speech_commands_processed',
):
    """Saves the processed datasets and element spec."""
    printer.print(f"\nSaving datasets to {save_dir}...")
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)

    train_save_path = os.path.join(save_dir, 'train')
    val_save_path = os.path.join(save_dir, 'val')
    test_save_path = os.path.join(save_dir, 'test')
    spec_save_path = os.path.join(save_dir, 'element_spec.pkl')
    info_save_path = os.path.join(save_dir, 'info.pkl')

    printer.print(f"Saving training dataset to {train_save_path}...")
    tf.data.Dataset.save(train_ds, train_save_path)
    printer.print(f"Saving validation dataset to {val_save_path}...")
    tf.data.Dataset.save(val_ds, val_save_path)
    printer.print(f"Saving test dataset to {test_save_path}...")
    tf.data.Dataset.save(test_ds, test_save_path)

    printer.print(f"Saving element spec to {spec_save_path}...")
    with open(spec_save_path, 'wb') as f:
        pickle.dump(element_spec, f)
    
    printer.print(f"Saving dataset info to {info_save_path}...")
    with open(info_save_path, 'wb') as f:
        pickle.dump(info, f)
    
    
    
    printer.print("Saved successfully.")

def load_datasets(save_dir): # Keep batch_size param for potential future use, but don't apply it here
    """Loads preprocessed datasets from disk. Datasets are returned unbatched."""
    printer.print(f"\nLoading processed datasets from {save_dir}...")
    t_start = time.time()

    train_save_path = os.path.join(save_dir, 'train')
    val_save_path = os.path.join(save_dir, 'val')
    test_save_path = os.path.join(save_dir, 'test')
    spec_save_path = os.path.join(save_dir, 'element_spec.pkl')
    info_save_path = os.path.join(save_dir, 'info.pkl')

    if not all(os.path.exists(p) for p in [train_save_path, val_save_path, test_save_path, spec_save_path, info_save_path]):
        printer.print("Error: Not all required dataset files/spec file found.")
        return None, None, None, None, None
    # Load dataset info
    try:
        with open(info_save_path, 'rb') as f:
            info = pickle.load(f)
        printer.print("Loaded dataset info from pickle.")
    except Exception as e:
        printer.print(f"Warning: Error loading dataset info from pickle: {e}")
        info = None
    # Load element spec separately (for return value, not for loading)
    loaded_spec = None
    try:
        with open(spec_save_path, 'rb') as f:
            loaded_spec = pickle.load(f)
        printer.print("Loaded element spec from pickle.")
    except Exception as e:
        printer.print(f"Warning: Error loading element spec from pickle: {e}")
        # Continue loading datasets, TF might infer the spec

    # Load datasets without explicitly passing the pickled spec
    try:
        printer.print("Loading training dataset...")
        # Let TF infer the spec from saved data
        train_ds = tf.data.Dataset.load(train_save_path)
        printer.print("Loading validation dataset...")
        val_ds = tf.data.Dataset.load(val_save_path)
        printer.print("Loading test dataset...")
        test_ds = tf.data.Dataset.load(test_save_path)
        printer.print("Datasets loaded successfully.")
        # Verify the inferred spec if the pickled one was loaded
        if loaded_spec and train_ds.element_spec != loaded_spec:
             printer.print("Warning: Inferred element spec differs from pickled spec.")
             printer.print(f"  Inferred: {train_ds.element_spec}")
             printer.print(f"  Pickled:  {loaded_spec}")
             # Use the inferred spec from the loaded dataset as it's more likely correct
             loaded_spec = train_ds.element_spec

    except Exception as e:
        printer.print(f"Error loading datasets: {e}")
        return None, None, None, None, None

    # Apply post-loading transformations (shuffling, caching, prefetching)
    # Shuffling should generally be done before batching
    # Apply shuffling here as it operates on individual elements
    printer.print("Shuffling, Caching, and Prefetching loaded datasets...")
    # Use a smaller shuffle buffer if memory is a concern, otherwise 10000 is often fine
    train_ds = train_ds.shuffle(10000)
    val_ds = val_ds.shuffle(1000)   # Shuffle validation too for consistency if needed

    # Cache the datasets in memory after shuffling
    # If the dataset is too large for RAM, consider caching to a file:
    # train_ds = train_ds.cache(os.path.join(save_dir, 'train_cache'))
    # val_ds = val_ds.cache(os.path.join(save_dir, 'val_cache'))
    # test_ds = test_ds.cache(os.path.join(save_dir, 'test_cache')) # Cache test set too if evaluated often
    # Or omit .cache() if it doesn't fit even on disk cache easily.
    train_ds = train_ds.cache()
    val_ds = val_ds.cache()
    # Optionally cache test_ds if you evaluate it frequently within the same script run
    # test_ds = test_ds.cache()


    # Prefetch after shuffling and caching
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)


    t_end = time.time()
    printer.print(f"Dataset loading and preparation (excluding batching) finished in {t_end - t_start:.2f} seconds.")

    # Return the loaded, shuffled, cached, prefetched but UNBATCHED datasets and the spec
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
    Returns train, val, test, spec, info
    """
    train, val, test, spec, info = load_datasets(save_dir)
    if train is None or val is None or test is None:
        printer.print("Datasets not found or loading failed. Downloading new datasets...")
        
        train, val, test, info = download_datasets(data_dir=download_dir)
        # Convert to spectrograms
        printer.print("Converting Train")
        train = convert_to_specs(train, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms, noise_levels)
        printer.print("Converting Val")
        val = convert_to_specs(val, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms)
        printer.print("Converting Test")
        test = convert_to_specs(test, wav_len, fsamp, n_channels, window_size_ms, window_stride_ms)
        # Save the datasets
        save_datasets(train, val, test, train.element_spec, info, save_dir)
        printer.print("Datasets downloaded and saved successfully.")
        return train, val, test, train.element_spec, info
    else:
        printer.print("Datasets loaded successfully from disk.")
        return train, val, test, spec, info
    

train, val, test, spec, info = get_datasets()


for spec, label in train.take(1):
    printer.print(f"Spec shape: {spec.shape}, Label: {label.numpy()}")
    # Check the shape of the spectrogram and label
    # Check the dtype of the spectrogram
    printer.print(f"Spectrogram dtype: {spec.dtype}")
    # Check the range of values in the spectrogram
    printer.print(f"Spectrogram min: {tf.reduce_min(spec).numpy()}, max: {tf.reduce_max(spec).numpy()}")