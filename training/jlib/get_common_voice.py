import tensorflow_datasets as tfds
import tensorflow_io as tfio
import tensorflow_io
import tensorflow as tf
import os
import pandas as pd
import pathlib
import pickle
import time
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op
from jutils import ColorPrinter, Colors, assert_dir, assert_file
from gen_full_dataset import get_datasets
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

def trim_noise(x: tf.Tensor) -> tf.Tensor:
    """Cut the first second and get the next second"""
    
    return x
def cast_to_int16(x: tf.Tensor) -> tf.Tensor:
    x = tf.divide(tf.add(x, 1), 2)
    x = tf.add(tf.multiply(x, i16_range), i16_min)
    x = tf.cast(x, tf.int16)
    return x
def get_waveform(file_path):
    """Decode an MP3 file to a tensor."""
    file = tf.io.read_file(file_path)
    audio: tf.Tensor = tensorflow_io.audio.decode_mp3(file)
    audio = tfio.audio.resample(audio, rate_in=48000, rate_out=16000)
    
    pos = tfio.audio.trim(audio, axis=0, epsilon=0.02)
    start = pos[0][0]
    end = pos[1][0]
    audio = audio[start:end]

    
    audio = cast_to_int16(audio)
    #audio = tf.expand_dims(audio, axis=-1)
    return audio

data_root = 'data/cv-corpus-7.0-singleword/en/'
def get_cv_dataset(split: str):
    tsv = os.path.join(data_root, f'{split}.tsv')
    tsv = pd.read_csv(tsv, sep='\t')
    tsv = tsv[['path', 'sentence']]

    clips_dir = os.path.join(data_root, 'clips')
    tsv['path'] = tsv['path'].apply(lambda x: os.path.join(clips_dir, str(x)))
    
    # Convert to tf.data.Dataset
    dataset = tf.data.Dataset.from_tensor_slices((tsv['path'].values, tsv['sentence'].values))
    dataset = dataset.map(lambda x, y: (get_waveform(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset

def combine_cv_sc(
    cv_dataset: tf.data.Dataset,
    sc_dataset: tf.data.Dataset,
    num_unknowns: int = 1000,
) -> tf.data.Dataset:
    word_to_idx = {
        'Firefox': 0,
        'zero': 1,
        'unknown' : 2,
        'silence' : 3,
    }   
    
    # Combine the datasets
    cv_only_positive = cv_dataset.filter(lambda x, y: tf.logical_or(
        tf.equal(y, 'Firefox'),
        tf.equal(y, 'zero')
    ))
    
    cv_without_positive = cv_dataset.filter(lambda x, y: tf.logical_not(
                                                            tf.logical_or(
                                                                tf.equal(y, 'Firefox'),
                                                                tf.equal(y, 'zero')
                                                            )))
    cv_without_positive = cv_without_positive.map(lambda x, y: (x, 'unkown'), num_parallel_calls=tf.data.AUTOTUNE)
    sc_without_silence = sc_dataset.filter(lambda x, y: tf.equal(y, 10))
    sc_without_silence = sc_without_silence.map(lambda x, y: (x, 'unknown'), num_parallel_calls=tf.data.AUTOTUNE)
    total_unknown = cv_without_positive.concatenate(sc_without_silence)
    total_unknown = total_unknown.shuffle(1000)
    total_unknown = total_unknown.take(num_unknowns)
    
    # Combine the datasets
    combined_dataset = cv_only_positive.concatenate(total_unknown)
    combined_dataset.map(lambda x, y: (x, word_to_idx[y]), num_parallel_calls=tf.data.AUTOTUNE)
    return combined_dataset
    

test = get_cv_dataset('test')
sum_len = 0
cnt = 0

for x, y in test:
    sum_len += x.shape[0] / 16000
    cnt += 1
print(f"Average length: {sum_len / cnt:.2f} seconds")