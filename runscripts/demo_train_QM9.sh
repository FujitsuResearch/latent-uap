# To enable each single run on a single thread
export OMP_NUM_THREADS=1 #important for CPU & numpy
# export MKL_NUM_THREADS=1
# export OPENBLAS_NUM_THREADS=1
# export NUMEXPR_NUM_THREADS=1
# export NUM_INTER_THREADS=1
# export NUM_INTRA_THREADS=1

# export NPROC=1 #to avoid multiple processes using the same GPU/CPU
# #FOR JAX
# export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1 inter_op_parallelism_threads=1 --xla_force_host_platform_device_count=1"


RUN=py_run_train_gen_demo.py
BIN=../source/main_gen_demo.py

SCRIPT_NAME=$(basename $0 .sh)
#FOLDER_NAME=$SCRIPT_NAME
FOLDER_NAME=QM9_demo

THREADS=1

SEEDS='0,1,2,3,4,5,6,7,8,9'

DATNAME='qm9'
NQUBITS=7
NANCILA=0
NATOMS=7
NRINGS=2

NDAT=488
BATCH_SIZE=100
EPOCHS=5000

NLAYERS='10'
DLATENTS=4
HIDDEN_DIM=32
HIDDEN_LAYERS=2

DIST_TYPE='wass'
VENDI_LAMBDA='0.0' # Vendi loss lambda
HYPER_TRIALS=-1


TRAIN_PRIOR=0 #let fix train prior to 0 for fixed prior

for NLAYERS in 10
do
for USE_PRIOR in 1
do
for N_EXPERTS in 4
do
for N_MODES in 4
do
SAVE=../results/$FOLDER_NAME/$DATNAME\_qubits_$NQUBITS\_dat_$NDAT\_npj_$NANCILA\_prior_$USE_PRIOR\_train_$TRAIN_PRIOR\_modes_$N_MODES\_experts_$N_EXPERTS
# Using taskset to limit the CPU cores used by the script
taskset -c 0-9 python $RUN --bin $BIN --batch_size $BATCH_SIZE --n_atoms $NATOMS --n_rings $NRINGS --hyper_trials $HYPER_TRIALS --hidden_dim $HIDDEN_DIM --hidden_layers $HIDDEN_LAYERS --rseed $SEEDS --n_outer_epochs $EPOCHS --dat_name $DATNAME --n_data $NDAT --n_qubits $NQUBITS --n_ancilla $NANCILA --save_dir $SAVE --n_layers $NLAYERS --dist_type $DIST_TYPE --d_latent $DLATENTS --N_experts $N_EXPERTS --n_modes $N_MODES --use_prior $USE_PRIOR --train_prior $TRAIN_PRIOR --vendi_lambda $VENDI_LAMBDA  --threads $THREADS 
done
done
done
done
