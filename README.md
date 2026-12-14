# Sample images from a Gaussian fit in a PCA latent space

The rank-8 basis is fitted on synthetic Gaussian blobs. The checked-in PNG is a display conversion of the PGM output. No neural network is required.

![Generated preview](sample.png)

## Run

Python 3.10+; no GPU or external model weights required.

```sh
python -m pip install -r requirements.txt
python generate.py --seed 42 --output latent.pgm
python -m unittest -v
```

This educational implementation was prepared with AI assistance and uses no private training data. MIT licensed.
