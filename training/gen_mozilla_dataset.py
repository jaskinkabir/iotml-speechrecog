import tensorflow_datasets as tfds
import tensorflow as tf
import pandas as pd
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
from gen_full_dataset import convert_to_specs
printer = ColorPrinter(Colors.GREEN)

i16min = -2**15
i16max = 2**15 - 1

scale_to_int16 = lambda x: tf.cast(0.5*x*(i16max-i16min), tf.int16)

def _assert_file(path):
    assert os.path.exists(path), f"Path {path} does not exist"
    assert os.path.isfile(path), f"Path {path} is not a file"

def _assert_dir(path):
    assert os.path.exists(path), f"Path {path} does not exist"
    assert os.path.isdir(path), f"Path {path} is not a directory"    

def get_file_lists(path = 'data/cv-corpus-7.0-singleword/en/'):
    _assert_dir(path)
    
    train_tsv_path = os.path.join(path, 'train.tsv')
    _assert_file(train_tsv_path)
    
