import tensorflow_datasets as tfds


def get_sets(download=False, data_dir='data/speech_commands'):
    """
    Download and load the speech commands dataset.
    """
    kwargs = {
        'name': 'speech_commands',
        'data_dir': data_dir,
        'download': download,
        'as_supervised': True,
        'with_info': True,
    }
    
    train, info = tfds.load(split='train', **kwargs)
    val, _ = tfds.load(split='valid', **kwargs)
    test, _ = tfds.load(split='test', **kwargs)
    return train, val, test, info

train, val, test, info = get_sets()
print(f"Train size: {len(train)}")
