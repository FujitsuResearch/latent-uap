# Runscript for "QVAE-MOLE: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation" (NeurIPS2024)

# @inproceedings{wu2024qvae,
#  title={QVAE-Mole: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation},
#  author={Wu, Huaijin and Ye, Xinyu and Yan, Junchi},
#  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
#  year={2024}
# }


# To enable each single run on a single thread
export OMP_NUM_THREADS=1
# export MKL_NUM_THREADS=1
# export OPENBLAS_NUM_THREADS=1
# export NUMEXPR_NUM_THREADS=1
# export NUM_INTER_THREADS=1
# export NUM_INTRA_THREADS=1

RUN=py_run_train_gen_MolQAE.py
BIN=../source/main_gen_MolQAE.py

SCRIPT_NAME=$(basename "$0" .sh)
FOLDER_NAME=20260327_QM9

SEEDS='0,1,2,3,4,5,6,7,8,9'

DATASET='qm9'
NQUBITS=7
NLATENTQUBITS=2
NBLOCKS='10'

NATOMS=8
NRINGS=2

BATCH_SIZE=100
EPOCHS=1000
HIDDEN_DIM=32
LR=0.01

INPUT_DIM=73
USE_MLP=0
USE_SIGMOID=0
KAPPA=20

OPTIM='adam'
WEIGHT_DECAY=0.0001
FOCAL_GAMMA=2

POSTPRECESS=0
THRESHOLD=0.2
MAX_ATOMS=12
NUM_CONDITION=0
PROPERTY_INDEX=0
N_SAMPLES=4236

DATA_FILE_PATH=../datasets/mol/

for NBLOCK in 10
do
SAVE=../results_ICML_rebut/${FOLDER_NAME}/${DATASET}_qubits_${NQUBITS}_blocks_${NBLOCK}_epochs_${EPOCHS}

taskset -c 0-9 python "$RUN" \
  --bin "$BIN" \
  --save_dir "$SAVE" \
  --dataset "$DATASET" \
  --data_file_path "$DATA_FILE_PATH" \
  --seed "$SEEDS" \
  --n_qubits "$NQUBITS" \
  --n_latent_qubits "$NLATENTQUBITS" \
  --n_blocks "$NBLOCK" \
  --use_MLP "$USE_MLP" \
  --input_dim "$INPUT_DIM" \
  --use_sigmoid "$USE_SIGMOID" \
  --kappa "$KAPPA" \
  --hidden_dim "$HIDDEN_DIM" \
  --num_epochs "$EPOCHS" \
  --lr "$LR" \
  --batch_size "$BATCH_SIZE" \
  --optim "$OPTIM" \
  --weight_decay "$WEIGHT_DECAY" \
  --focal_gamma "$FOCAL_GAMMA" \
  --atom_weight "" \
  --postprecess "$POSTPRECESS" \
  --threshold "$THRESHOLD" \
  --max_atoms "$MAX_ATOMS" \
  --num_condition "$NUM_CONDITION" \
  --property_index "$PROPERTY_INDEX" \
  --n_rings "$NRINGS" \
  --n_atoms "$NATOMS" \
  --n_samples "$N_SAMPLES"
done