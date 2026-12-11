"""Keep recorded text hashes reproducible across Git checkout line endings."""
from hashlib import sha256


def text_digest_matches(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() == expected:
        return True
    lf = data.replace(b"\r\n", b"\n")
    return any(sha256(form).hexdigest() == expected for form in (lf, lf.replace(b"\n", b"\r\n")))
