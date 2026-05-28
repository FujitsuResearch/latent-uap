export OMP_NUM_THREADS=64 # For OpenMP parallelism in JAX/XLA
# FOR JAX
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=64 inter_op_parallelism_threads=64"

# export MKL_NUM_THREADS=1
# export OPENBLAS_NUM_THREADS=1
# export NUMEXPR_NUM_THREADS=1
# export NUM_INTER_THREADS=1
# export NUM_INTRA_THREADS=1

# export NPROC=1 #to avoid multiple processes using the same GPU/CPU


RUN=../source/check_BP_PQC.py

SCRIPT_NAME=$(basename $0 .sh)
FOLDER_NAME=demo_check_BP_PQC

DATNAME='fixed_multi_cluster'
NQUBITS=4
NANCILA=2

NDAT=2048
BATCH_SIZE=128

NINIT=1024
CHUNK_SIZE=64
NCOMP=0

DLATENTS=4
HIDDEN_DIM=32
HIDDEN_LAYERS=2

DIST_TYPE='wass'
SAVE=../results/$FOLDER_NAME

for USE_PRIOR in 0 1
do
for NQUBITS in 4 8
do
for N_EXPERTS in 1
do
for N_MODES in 1
do
for NLAYERS in 1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100
do
# Using taskset to limit the CPU cores used by the script
taskset -c 0-63 python $RUN --batch_size $BATCH_SIZE --hidden_dim $HIDDEN_DIM --n_init $NINIT --n_grad_comps $NCOMP --chunk_size $CHUNK_SIZE --hidden_layers $HIDDEN_LAYERS --dat_name $DATNAME --n_data $NDAT --n_qubits $NQUBITS --n_ancilla $NANCILA --save_dir $SAVE --n_layers $NLAYERS --dist_type $DIST_TYPE --d_latent $DLATENTS --N_experts $N_EXPERTS --n_modes $N_MODES --use_prior $USE_PRIOR 
done
done
done
done
done