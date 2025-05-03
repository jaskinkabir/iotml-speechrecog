import tensorflow_datasets as tfds
import tensorflow_io as tfio
import tensorflow_io
import tensorflow as tf
import os
import pandas as pd
import json
from tqdm import tqdm
import pathlib
import pickle
import time
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op
from .jutils import ColorPrinter, Colors, assert_dir, assert_file
from .gen_full_dataset import download_datasets, convert_to_specs, load_datasets, save_datasets
printer = ColorPrinter(Colors.GREEN)

i16_max = 2**15 - 1
i16_min = -2**15
i16_range = i16_max - i16_min

cv_words = ['Firefox', "zero"]

word_to_idx = {
    'Firefox': 0,
    'zero': 1,
    'unknown' : 2,
    'silence' : 3,
}

idx_to_word = {
    0: 'Firefox',
    1: 'zero',
    2: 'unknown',
    3: 'silence',
}


def cast_to_int16(x: tf.Tensor) -> tf.Tensor:
    x = tf.divide(tf.add(x, 1), 2)
    x = tf.add(tf.multiply(x, i16_range), i16_min)
    x = tf.cast(x, tf.int16)
    return x

def get_silence(file_path, wav_len=16000): # Add wav_len parameter
    """Get the initial silence (up to wav_len) from an MP3 file."""
    file = tf.io.read_file(file_path)
    audio: tf.Tensor = tensorflow_io.audio.decode_mp3(file)

    if tf.shape(audio)[-1] == 2:
        audio = tf.reduce_mean(audio, axis=-1) # Convert stereo to mono
    elif tf.shape(audio)[-1] == 1:
        audio = tf.squeeze(audio, axis=-1)

    audio = tfio.audio.resample(
        audio,
        rate_in=tf.cast(48000, tf.int64),
        rate_out=tf.cast(16000, tf.int64)
    )

    # Get start index (end of initial silence)
    pos = tfio.audio.trim(audio, axis=0, epsilon=0.015)
    start_index = tf.cast(pos[0], dtype=tf.int32)

    # Slice the initial silence
    silence_duration = start_index
    begin = tf.constant([0], dtype=tf.int32) # Start at the beginning
    size = tf.stack([silence_duration])

    # Use tf.cond to handle cases where trim finds no silence at the start
    silence = tf.cond(
        silence_duration > 0,
        lambda: tf.slice(audio, begin, size),
        lambda: tf.clip_by_value(
            tf.random.normal(
                [wav_len],
                stddev=0.25,
                dtype=audio.dtype
            ),
            -1,
            1
        )
    ) # Generate random noise if no silence found

    # Pad or truncate to wav_len
    silence_len = tf.shape(silence)[0]
    padding = wav_len - silence_len
    # Pad if too short
    silence = tf.cond(padding > 0,
                      lambda: tf.pad(silence, [[0, padding]]),
                      lambda: silence)
    # Truncate if too long
    silence = tf.cond(silence_len > wav_len,
                      lambda: tf.slice(silence, [0], [wav_len]),
                      lambda: silence)
    # Ensure final shape is set correctly
    silence.set_shape([wav_len])

    return cast_to_int16(silence)
    
    
def get_waveform(file_path):
    """Decode an MP3 file to a tensor"""
    file = tf.io.read_file(file_path)
    audio: tf.Tensor = tensorflow_io.audio.decode_mp3(file)
    
    if tf.shape(audio)[-1] == 2:
        audio = tf.reduce_mean(audio, axis=-1) # Convert stereo to mono
    elif tf.shape(audio)[-1] == 1:
        audio = tf.squeeze(audio, axis=-1)

    audio = tfio.audio.resample(
        audio,
        rate_in=tf.cast(48000, tf.int64), # Use tf.cast for safety
        rate_out=tf.cast(16000, tf.int64) # Use tf.cast for safety
    )

    # Get start and end indices correctly
    pos = tfio.audio.trim(audio, axis=0, epsilon=0.015) # pos shape [2]
    start_index = tf.cast(pos[0], dtype=tf.int32) # Correct indexing
    end_index = tf.cast(pos[1], dtype=tf.int32)   # Correct indexing
    duration = end_index - start_index

    def slice_mono_audio():
        begin = tf.stack([start_index]) # Shape [1]
        size = tf.stack([duration])     # Shape [1]
        return tf.slice(audio, begin, size)

    # Use tf.cond with the simplified slice function
    audio = tf.cond(duration > 0,
                    slice_mono_audio,
                    lambda: tf.constant([], dtype=audio.dtype)) # Shape [0]

    # Cast to int16 *after* all float processing
    audio = cast_to_int16(audio)
    return audio
    
data_root = 'data/cv-corpus-7.0-singleword/en/'
def get_cv_dataset(split: str) -> tf.data.Dataset:
    tsv = os.path.join(data_root, f'{split}.tsv')
    tsv = pd.read_csv(tsv, sep='\t')
    tsv = tsv[['path', 'sentence']]

    clips_dir = os.path.join(data_root, 'clips')
    tsv['path'] = tsv['path'].apply(lambda x: os.path.join(clips_dir, str(x)))
    
    # tsv['waveform'] = tsv['path'].apply(lambda x: get_waveform(x))
    # printer.print("done waveform test")
    
    # Convert to tf.data.Dataset
    file_dataset = tf.data.Dataset.from_tensor_slices((tsv['path'].values, tsv['sentence'].values))
    
    dataset = file_dataset.map(lambda x, y: (get_waveform(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    
    silence_dataset = file_dataset.map(lambda x, y: (get_silence(x), 'silence'), num_parallel_calls=tf.data.AUTOTUNE)
    
    dataset = dataset.concatenate(silence_dataset)
    dataset = dataset.filter(lambda x, y: tf.greater(tf.shape(x)[0], 0)) # Filter out empty tensors
    
    return dataset

def combine_cv_sc(
    cv_dataset: tf.data.Dataset,
    sc_dataset: tf.data.Dataset,
    num_unknowns: int = 1000,
    num_silences: int = 1000,
) -> tf.data.Dataset:
    word_to_idx = {
        'Firefox': 0,
        'zero': 1,
        'unknown' : 2,
        'silence' : 3,
    }   
    
    # Combine the datasets
    cv_only_positive = cv_dataset.filter(
        lambda x, y: tf.logical_or(
                tf.equal(y, 'Firefox'),
                tf.equal(y, 'zero'),
        )
    )
    
    cv_unknown = cv_dataset.filter(
        lambda x, y: tf.logical_and(
            tf.logical_and(
                tf.not_equal(y, 'Firefox'),
                tf.not_equal(y, 'zero'),
            ),
            tf.not_equal(y, 'silence')
        )
    )
    cv_unknown = cv_unknown.map(lambda x, y: (x, 'unknown'), num_parallel_calls=tf.data.AUTOTUNE)
    cv_silence = cv_dataset.filter(lambda x, y: tf.equal(y, 'silence'))
    
    sc_without_silence = sc_dataset.filter(lambda x, y: tf.not_equal(y, 10))
    sc_without_silence = sc_without_silence.map(lambda x, y: (x, 'unknown'), num_parallel_calls=tf.data.AUTOTUNE)
    sc_only_silence = sc_dataset.filter(lambda x, y: tf.equal(y, 10))
    sc_only_silence = sc_only_silence.map(lambda x, y: (x, 'silence'), num_parallel_calls=tf.data.AUTOTUNE)
    
    total_unknown = cv_unknown.concatenate(sc_without_silence)

    total_unknown = total_unknown.shuffle(1000)
    total_unknown = total_unknown.take(num_unknowns)
    
    silence_dataset = cv_silence.concatenate(sc_only_silence)
    silence_dataset = silence_dataset.shuffle(1000)

    silence_dataset = silence_dataset.take(num_silences)
    
    # Combine the datasets
    combined_dataset_str = cv_only_positive.concatenate(total_unknown).concatenate(silence_dataset)
    
    
    def map_string_to_int(x, y_str):
        # Use tf.case for slightly cleaner nested conditions
        label_int = tf.case([
            (tf.equal(y_str, 'Firefox'), lambda: tf.constant(0, dtype=tf.int64)),
            (tf.equal(y_str, 'zero'), lambda: tf.constant(1, dtype=tf.int64)),
            (tf.equal(y_str, 'unknown'), lambda: tf.constant(2, dtype=tf.int64)), # Corrected typo
            (tf.equal(y_str, 'silence'), lambda: tf.constant(3, dtype=tf.int64))
        ], default=lambda: tf.constant(-1, dtype=tf.int64), exclusive=True) # Default for safety

        # Return the full element structure (audio, integer_label)
        return x, label_int
    combined_dataset_int = combined_dataset_str.map(map_string_to_int, num_parallel_calls=tf.data.AUTOTUNE)
    combined_dataset_int = combined_dataset_int.filter(lambda x, y_int: y_int != -1)
    return combined_dataset_int

def augment_spectrograms(
    dataset: tf.data.Dataset,
    time_masks,
    freq_masks,
    time_param = 15,
    freq_param = 15,
    augment_classes = [0, 1],
    
):
    positive_ds = dataset.filter(
        lambda x, y: tf.reduce_any(tf.equal(y, augment_classes))
    )
    negative_ds = dataset.filter(
        lambda x, y: tf.reduce_any(tf.not_equal(y, augment_classes))
    )
    
    def apply_manual_freq_mask(x, y, freq_param_local):
        # x shape: [time, freq, channels] e.g., [20, 32, 1]
        spectrogram_shape = tf.shape(x)
        # time_steps = spectrogram_shape[0] # Not needed for freq mask
        freq_bins = spectrogram_shape[1]
        
        # Choose random start frequency f0
        f = tf.minimum(freq_param_local, freq_bins) # Actual mask length
        max_val = tf.maximum(0, freq_bins - f + 1)
        f0 = tf.random.uniform(shape=(), minval=0, maxval=max_val, dtype=tf.int32)

        # Create the boolean mask for the frequency dimension
        freq_mask_indices = tf.range(f0, f0 + f)
        freq_mask_bool = tf.reduce_any(tf.equal(tf.range(freq_bins)[:, tf.newaxis], freq_mask_indices), axis=1)

        # Expand the mask to be broadcastable with the spectrogram [1, freq, 1]
        broadcastable_mask = freq_mask_bool[tf.newaxis, :, tf.newaxis]

        # Apply the mask using tf.where
        masked_spectrogram = tf.where(broadcastable_mask, tf.zeros_like(x), x)
        
        # Ensure the shape is preserved
        masked_spectrogram = tf.ensure_shape(masked_spectrogram, x.shape)

        return masked_spectrogram, y

    def apply_manual_time_mask(x, y, time_param_local):
        # x shape: [time, freq, channels] e.g., [20, 32, 1]
        spectrogram_shape = tf.shape(x)
        time_steps = spectrogram_shape[0]
        # freq_bins = spectrogram_shape[1] # Not needed for broadcasting with tf.where

        # Choose random start time t0
        # Ensure t0 allows the mask of length time_param_local to fit
        t = tf.minimum(time_param_local, time_steps) # Actual mask length
        # Ensure maxval is non-negative for uniform distribution
        max_val = tf.maximum(0, time_steps - t + 1)
        t0 = tf.random.uniform(shape=(), minval=0, maxval=max_val, dtype=tf.int32)

        # Create the boolean mask for the time dimension
        time_mask_indices = tf.range(t0, t0 + t)
        time_mask_bool = tf.reduce_any(tf.equal(tf.range(time_steps)[:, tf.newaxis], time_mask_indices), axis=1)

        # Expand the mask to be broadcastable with the spectrogram [time, 1, 1]
        broadcastable_mask = time_mask_bool[:, tf.newaxis, tf.newaxis]

        # Apply the mask using tf.where
        # tf.where handles broadcasting the mask and the zero value
        masked_spectrogram = tf.where(broadcastable_mask, tf.zeros_like(x), x)

        return masked_spectrogram, y
    
    positive_ds = positive_ds.shuffle(1000)

    time_ds = positive_ds.take(time_masks).map(
        # Use the manual implementation
        lambda spec, label: apply_manual_time_mask(spec, label, time_param_local=time_param),
        num_parallel_calls=tf.data.AUTOTUNE)
    freq_ds = positive_ds.take(freq_masks).map(
        # Use the manual frequency mask implementation
        lambda spec, label: apply_manual_freq_mask(spec, label, freq_param_local=freq_param),
        num_parallel_calls=tf.data.AUTOTUNE)
    
    aug_ds = negative_ds.concatenate(
            time_ds
        ).concatenate(
            freq_ds
        ).concatenate(
            positive_ds
        )
    
    return aug_ds
    
    

def get_common_voice_dataset(
    sc_download_dir='data/speech_commands',
    save_dir='data/combined',
    wav_len=16000,
    fsamp = 16000,
    n_channels = 32,
    window_size_ms = 64,
    window_stride_ms = 48,
    noise_levels = [0.05, 0.1, 0.15, 0.2],
    save = True,
    count=True,
    recompute = False,
):
    train_specs, val_specs, test_specs, spec, info = load_datasets(save_dir)
    
    if train_specs is None or recompute:
        printer.print("Datasets not found or loading failed. Downloading new datasets...")
        train_sc, val_sc, test_sc, info = download_datasets(sc_download_dir)
        
        printer.print("Loading Common Voice datasets...")
        train_cv = get_cv_dataset('train')
        val_cv = get_cv_dataset('dev')
        test_cv = get_cv_dataset('test')
        
        printer.print("Combining datasets...")
        train_combined = combine_cv_sc(train_cv, train_sc, num_unknowns=15000, num_silences = 15000)
        val_combined = combine_cv_sc(val_cv, val_sc, num_unknowns=1000, num_silences=1000)
        test_combined = combine_cv_sc(test_cv, test_sc, num_unknowns=1000, num_silences=1000)
        
        printer.print("Generating spectrograms...")
        train_specs = convert_to_specs(
            train_combined,
            wav_len=wav_len,
            fsamp = fsamp,
            n_channels = n_channels,
            window_size_ms = window_size_ms,
            window_stride_ms = window_stride_ms,
            noise_levels = noise_levels,
            max_label = 1,
        )  
        train_specs = augment_spectrograms(
            train_specs,
            time_masks = 2000,
            freq_masks = 2000,
            time_param=15,
            freq_param=15,
        )
            
        
        val_specs = convert_to_specs(
            val_combined,
            wav_len=wav_len,
            fsamp = fsamp,
            n_channels = n_channels,
            window_size_ms = window_size_ms,
            window_stride_ms = window_stride_ms,
            max_label = 1,
            noise_levels = None,
        )
        
        test_specs = convert_to_specs(
            test_combined,
            wav_len=wav_len,
            fsamp = fsamp,
            n_channels = n_channels,
            window_size_ms = window_size_ms,
            window_stride_ms = window_stride_ms,
            max_label = 1,
            noise_levels = None,
        )
        
        if count:
            printer.print("Counting classes in datasets...")
            count_classes(train_specs, "train")
            count_classes(val_specs, "val")
            count_classes(test_specs, "test")
        if save:
            printer.print("Saving datasets to disk...")
            save_datasets(
                train_specs,
                val_specs,
                test_specs,
                train_specs.element_spec,
                info,
                save_dir
            )
        printer.print("Datasets loaded successfully.")
        
        return train_specs, val_specs, test_specs, train_specs.element_spec, info
    else:
        printer.print("Datasets loaded successfully from disk.")
        return train_specs, val_specs, test_specs, spec, info


def count_classes(dataset, name):
    label_counts = {}
    progress_bar = tqdm(
        iterable=dataset,
        desc=f"Counting classes in {name} set",
        unit=' Samples'
    )
    label_counts = {
        0 : 0,
        1 : 0,
        2 : 0,
        3 : 0,
    }
    
    for _, y in progress_bar:
        label_counts[int(y.numpy())] += 1
    printer.print(label_counts)
    
    with open(f"data/combined/{name}_class_counts.json", "w") as f:
        json.dump(label_counts, f, indent=4)
    printer.print(f"Class counts saved to {name}_class_counts.json")

import concurrent.futures

if __name__ == "__main__":
    
    threadpool = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    train, val, test, spec, info = get_common_voice_dataset(save=False, recompute=True)
    
    threadpool.submit(count_classes, train, "train")
    threadpool.submit(count_classes, val, "val")
    threadpool.submit(count_classes, test, "test")
    threadpool.shutdown(wait=True)
