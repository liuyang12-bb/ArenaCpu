"""Load the pinned official GPT-2 encoding using an already-populated cache."""

from hashlib import sha1
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def encoding(data_dir):
    import tiktoken

    from benchmark.prepare_data import ENCODING_FILES

    cache = data_dir / ".tiktoken"
    for url, _ in ENCODING_FILES:
        if not (cache / sha1(url.encode(), usedforsecurity=False).hexdigest()).is_file():
            raise FileNotFoundError("GPT-2 encoding cache absent. Run benchmark.prepare_data first.")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    enc = tiktoken.get_encoding("gpt2")
    if enc.n_vocab != 50257 or enc.eot_token != 50256:
        raise ValueError("Unexpected GPT-2 vocabulary")
    return enc
