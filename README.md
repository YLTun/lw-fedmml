# LW-FedMML: Layer-Wise and Progressive Training for Federated Multimodal Learning

Code for the paper **"Resource-Efficient Federated Multimodal Learning via Layer-Wise and Progressive Training"**, IEEE Internet of Things Journal, vol. 12, no. 13, 2025.

**Ye Lin Tun, Chu Myaet Thwal, Minh N. H. Nguyen, Choong Seon Hong**<br>
Kyung Hee University; Vietnam-Korea University of Information and Communication Technology

[[Paper (IEEE Xplore)]](https://doi.org/10.1109/JIOT.2025.3554541)

Multimodal models need a separate encoder for each modality, so they are larger and more expensive to train than unimodal ones. In federated learning, that cost falls on client devices with limited memory, compute and bandwidth, and clients that cannot afford end-to-end training are left out.

**LW-FedMML** splits training into stages. Each stage adds a new block to every encoder and trains only that block (and the heads), while earlier blocks stay frozen. Clients therefore hold gradients for a small part of the model and exchange only the active block with the server. **Prog-FedMML** grows the model the same way but keeps training the earlier blocks; it costs more than LW-FedMML but can outperform end-to-end training.

<p align="center"><img src="media/lw-fedmml-overview.png" width="100%"></p>

*LW-FedMML in the instance discrimination setting. At each stage, only the newly added blocks (green) and the projection heads are trained and exchanged with the server; earlier blocks are frozen.*

The code covers two settings:

- **Instance discrimination (CLIP-style)** on COCO image–caption pairs, with a ViT-Tiny image encoder and a DistilBERT text encoder.
- **Supervised audiovisual classification** on the ADVANCE aerial scene dataset, with a ViT-Tiny image encoder and a distilled Audio Spectrogram Transformer (DistilAST).

## Results

COCO retrieval (Recall@K, %), 10 clients, 90 rounds. Resource requirements are per client, relative to end-to-end FedMML.

| Method | Memory | FLOPs | Comm. | T→I R@1 | T→I R@5 | T→I R@10 | I→T R@1 | I→T R@5 | I→T R@10 |
|---|---|---|---|---|---|---|---|---|---|
| FedMML (end-to-end) | 1.00× | 1.00× | 1.00× | 26.31 | 55.06 | 67.91 | 37.48 | 66.00 | 78.12 |
| Prog-FedMML | 0.95× | 0.59× | 0.82× | **27.42** | **56.14** | **69.38** | **39.02** | **68.32** | **79.10** |
| LW-FedMML | **0.37×** | **0.42×** | **0.43×** | 25.22 | 53.82 | 66.92 | 35.52 | 65.78 | 76.88 |

ADVANCE audiovisual scene recognition with concatenation fusion:

| Method | Memory | FLOPs | Comm. | F1 | Accuracy |
|---|---|---|---|---|---|
| FedMML (end-to-end) | 1.00× | 1.00× | 1.00× | **74.78** | 95.46 |
| Prog-FedMML | 1.00× | 0.91× | 0.95× | 73.80 | **95.76** |
| LW-FedMML | **0.63×** | **0.41×** | **0.54×** | 73.11 | 95.17 |


## Repository structure

| File | Contents |
|---|---|
| `LW_CLIP_COCO_FL.ipynb`, `PROG_CLIP_COCO_FL.ipynb` | LW-FedMML and Prog-FedMML on COCO (training, retrieval and zero-shot evaluation) |
| `LW_SUP_ADVANCE_FL.ipynb`, `PROG_SUP_ADVANCE_FL.ipynb` | LW-FedMML and Prog-FedMML on ADVANCE |
| `configs/` | One config per notebook (dataset paths, model, learning rates, stages) |
| `model.py` | Encoders, projection and prediction heads, and functions that add blocks at each stage. Also includes the modules for the additional experiments in the paper (fusion variants, ResNet-18 image encoder, UCI-HAR sensor data and the FedHGB comparison), which have no notebooks here |
| `train_val_manager.py` | Local training, validation and retrieval metrics |
| `data_manager.py` | Datasets and transforms |
| `federated_learning.py` | FedAvg aggregation |
| `layer_weights_saver.ipynb` | Saves the pretrained weights of each encoder block separately |
| `ADVANCE_train_test_split.ipynb`, `ADVANCE_dirichlet_distribution.ipynb` | Train/test split and Dirichlet client splits for ADVANCE |

## Setup

The experiments used Python 3.12 and PyTorch with Hugging Face Transformers. The full Conda environment is in `torch_multimodal_env.yml`:

```bash
conda env create -f torch_multimodal_env.yml
conda activate torch_multimodal_env
```

You do not need the exact versions; a recent PyTorch, torchvision, Transformers and Jupyter should work.

The notebooks set `HF_HOME=../huggingface_cache/` and expect datasets under `../datasets/` (one level above the repository). Change these in the first notebook cell and in `configs/` to match your machine.

## Usage

**1. Save pretrained block weights.** Run `layer_weights_saver.ipynb` once. It downloads ViT-Tiny, DistilBERT and DistilAST from Hugging Face and saves each block to `./pretrained_weights/`, so that every stage can load only the blocks it adds.

**2. Prepare the data.**

- **COCO:** download the 2017 train/val images and caption annotations, then set `train_dir`, `train_anno_dir`, `val_dir` and `val_anno_dir` in `configs/LW_CLIP_COCO_FL.py` and `configs/PROG_CLIP_COCO_FL.py`. The training set is split uniformly across clients inside the notebook. For our experiments we stored the images downscaled to half resolution to speed up data loading; this step is optional, since all images are resized to 224 × 224 during training and evaluation.
- **ADVANCE:** download the dataset, then
  1. run `ADVANCE_train_test_split.ipynb` to create `train/` and `test/` splits (80/20);
  2. run `ADVANCE_dirichlet_distribution.ipynb` to split the training set across clients. `num_clients` and `beta` set the number of clients and the degree of heterogeneity (smaller `beta` means more heterogeneous); the output folder is `c_<num_clients>_beta_<beta>_train/`.

  Point the paths in `configs/LW_SUP_ADVANCE_FL.py` and `configs/PROG_SUP_ADVANCE_FL.py` to these folders.

**3. Train and evaluate.** Run the notebook for the method and dataset:

| | COCO | ADVANCE |
|---|---|---|
| LW-FedMML | `LW_CLIP_COCO_FL.ipynb` | `LW_SUP_ADVANCE_FL.ipynb` |
| Prog-FedMML | `PROG_CLIP_COCO_FL.ipynb` | `PROG_SUP_ADVANCE_FL.ipynb` |

Each notebook trains stage by stage, saves checkpoints and logs to `./output/<experiment>/`, resumes automatically from the last checkpoint, and ends with evaluation (Recall@K and zero-shot accuracy for COCO; accuracy, precision, recall and F1 for ADVANCE). The number of stages, rounds per stage, blocks added per stage and per-stage learning rates are set in the corresponding config file.

## Citation

```bibtex
@article{tun2025lwfedmml,
  title   = {Resource-Efficient Federated Multimodal Learning via Layer-Wise and Progressive Training},
  author  = {Tun, Ye Lin and Thwal, Chu Myaet and Nguyen, Minh N. H. and Hong, Choong Seon},
  journal = {IEEE Internet of Things Journal},
  volume  = {12},
  number  = {13},
  pages   = {23207--23221},
  year    = {2025},
  doi     = {10.1109/JIOT.2025.3554541}
}
```

## License

BSD 3-Clause, see [LICENSE](LICENSE).
