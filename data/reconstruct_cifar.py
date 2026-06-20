import pyarrow.parquet as pq
import numpy as np, io, time
from PIL import Image

def load(path):
    t=time.time()
    tbl = pq.read_table(path)
    cols = tbl.column_names
    print("columns:", cols, "rows:", tbl.num_rows)
    d = tbl.to_pydict()
    # find image col and label col
    img_col = 'img' if 'img' in cols else ('image' if 'image' in cols else cols[0])
    lab_col = 'label' if 'label' in cols else ('fine_label' if 'fine_label' in cols else cols[-1])
    imgs = d[img_col]; labels = d[lab_col]
    N=len(imgs)
    arr = np.zeros((N,32,32,3), dtype=np.uint8)
    for i,im in enumerate(imgs):
        b = im['bytes'] if isinstance(im, dict) else im
        a = np.array(Image.open(io.BytesIO(b)).convert('RGB'))
        arr[i]=a
    lab = np.array(labels, dtype=np.int64)
    print(f"  {path}: {N} imgs in {time.time()-t:.1f}s, shape={arr.shape}, labels {lab.min()}..{lab.max()}")
    return arr, lab

tr_x, tr_y = load('hf_parquet/train.parquet')
te_x, te_y = load('hf_parquet/test.parquet')
assert tr_x.shape==(50000,32,32,3) and te_x.shape==(10000,32,32,3), (tr_x.shape, te_x.shape)
classes = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
np.savez('cifar10.npz', train_data=tr_x, train_labels=tr_y,
         test_data=te_x, test_labels=te_y, classes=np.array(classes))
import os
print("saved cifar10.npz", os.path.getsize('cifar10.npz')//1024//1024, "MB")
# sanity: class balance
import collections
print("train class counts:", collections.Counter(tr_y.tolist()))
