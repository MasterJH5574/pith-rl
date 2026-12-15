# Sourced inside a Slurm step of a dep-check job (adapted from cta-audit/rig/env.sh).
G=/mnt/weka/shrd/ci/haok/pith-rl/dep-check
IMG=${DC_IMG:-/mnt/weka/shrd/ci/haok/pith-rl/image-v12q/runtime/tirx-enroot/tirx-96264a4b7ce028904144c6a161cd7a880c0721a671d127bc291c892e03f04423.sqsh}
CHECKOUT=${DC_CHECKOUT:-/mnt/weka/shrd/ci/haok/pith-rl/image-v12q-checkout}
J=/tmp/dc-$UID-$SLURM_JOB_ID
export ENROOT_DATA_PATH=$J/data ENROOT_RUNTIME_PATH=$J/run ENROOT_CACHE_PATH=$J/cache
export ENROOT_TEMP_PATH=$J/tmp ENROOT_CONFIG_PATH=$J/config ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
export ENROOT_MOUNT_HOME=no NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES=
