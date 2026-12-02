"""Download FI-2010 and build data/fi2010.npz: the 40 order-book columns, the shipped labels and a time split."""
from hashlib import sha256
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

from lob.data import BOOK_COLS, DATA_FILE, HORIZONS

URL = ("https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books"
       "/master/data/data.zip")  # the DecPre, NoAuction files as distributed by the DeepLOB authors
SHA256 = "7a5564290a504bdc104dccaf44aa6c0b3857bf1db6b0517b9b88577c2def3e5f"
RAW = DATA_FILE.with_name("fi2010_raw.zip")
DAYS = {"Train_Dst_NoAuction_DecPre_CF_7.txt": "1-7", "Test_Dst_NoAuction_DecPre_CF_7.txt": "8",
        "Test_Dst_NoAuction_DecPre_CF_8.txt": "9", "Test_Dst_NoAuction_DecPre_CF_9.txt": "10"}
# Each file is 5 stocks back to back with no marker; these are the rows where one stock ends and the next begins.
CUTS = {"Train_Dst_NoAuction_DecPre_CF_7.txt": [23336, 68210, 106759, 161434],
        "Test_Dst_NoAuction_DecPre_CF_7.txt": [2647, 11309, 19900, 33129],
        "Test_Dst_NoAuction_DecPre_CF_8.txt": [1873, 11144, 21180, 34060],
        "Test_Dst_NoAuction_DecPre_CF_9.txt": [1888, 7016, 12738, 18559]}
TRAIN_DAYS = "1-7"
VAL_FRACTION = 0.2  # last part of each stock's training days
RELABEL = np.array([-1, 2, 1, 0], dtype="int8")  # file: 1 up, 2 stationary, 3 down -> 0 down, 1 stationary, 2 up


def main():
    if not RAW.exists():
        print("downloading", URL)
        urlretrieve(URL, RAW)
    if sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{RAW} does not match the expected checksum; delete it and rerun")

    stock, day, split, book, labels = [], [], [], [], []
    with ZipFile(RAW) as archive:
        for name, days in DAYS.items():
            print("reading", name)
            with archive.open(name) as f:
                snapshots = np.loadtxt(f).T  # stored sideways: one column per snapshot, 149 values each
            for number, s in enumerate(np.split(snapshots, CUTS[name]), 1):
                stock.append(np.full(len(s), number, dtype="int8"))
                day.append(np.full(len(s), days))
                split.append(np.where(np.arange(len(s)) < (1 - VAL_FRACTION) * len(s), "train", "val")
                             if days == TRAIN_DAYS else np.full(len(s), "test"))
                book.append(s[:, :40].astype("float32"))  # 10 levels of ask price, ask volume, bid price, bid volume
                labels.append(RELABEL[s[:, -5:].astype(int)])  # one label per horizon

    book, labels = np.concatenate(book), np.concatenate(labels)
    np.savez_compressed(DATA_FILE, stock=np.concatenate(stock), day=np.concatenate(day), split=np.concatenate(split),
                        **{c: book[:, i] for i, c in enumerate(BOOK_COLS)},
                        **{f"label_k{k}": labels[:, i] for i, k in enumerate(HORIZONS)})
    print(f"wrote {DATA_FILE}: {len(book)} snapshots")


if __name__ == "__main__":
    main()
