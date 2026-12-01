"""Download the IBM sample without silently replacing an existing dataset."""
import hashlib
from urllib.request import urlopen

from churnlens.data import DATA_SHA256, DATA_URL, ROOT, load_data, sha256


def main():
    path = ROOT / 'data/telco.csv'
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        payload = urlopen(DATA_URL, timeout=60).read()
        if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
            raise ValueError('Downloaded dataset differs from the recorded IBM sample')
        path.write_bytes(payload)
    if sha256(path) != DATA_SHA256:
        raise ValueError('Local dataset differs from the recorded IBM sample')
    X, _ = load_data(path)
    print(f'Validated {len(X)} rows; SHA-256: {sha256(path)}')


if __name__ == '__main__':
    main()
