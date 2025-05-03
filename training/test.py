from jlib.get_common_voice import get_common_voice_dataset, count_classes

import concurrent.futures

if __name__ == "__main__":
    
    threadpool = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    train, val, test, spec, info = get_common_voice_dataset(save=False, recompute=False)
    
    threadpool.submit(count_classes, train, "train")
    threadpool.submit(count_classes, val, "val")
    threadpool.submit(count_classes, test, "test")
    threadpool.shutdown(wait=True)