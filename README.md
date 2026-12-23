# LABEL

Python 3.10–3.12. Install a PyTorch build for the target device, then run
`python -m pip install -r requirements.txt`. The following examples run the
proposed methods in Tables II and III from this directory.

```sh
python run.py --dataset cora --label_rate 0.5
python run.py --dataset ogbn-arxiv --label_rate 0.1 --laer_mode mask_laer
python run.py --dataset texas --label_rate 3 --backbone gcn
python run.py --dataset texas --label_rate 3 --backbone h2gcn
```

Rates are percentages. See `data.py` for the three rates per dataset. The
default is one run at the middle rate. Use the same `--root` for all methods.
On first use, independent random keys for each dataset, rate and run are
stored in `<root>/runs` and reused across methods. A new root gives fresh
draws. Datasets are downloaded on demand. For offline arXiv runs place the
official `arxiv.zip` in the root directory.

GCN uses sparse matrix multiplication with a differentiable local term for
candidate edges. Mask-LAER requires GCN. Only ogbn-arxiv uses local SNC.
The script reports test counts, mean accuracy and sample standard deviation
for repeated runs, and peak allocated memory on CUDA.
