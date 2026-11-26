#!/bin/bash
set -eu
cd /home/shi/project/sts2ai
ulimit -c 0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DOTNET_PROCESSOR_COUNT=1 DOTNET_ROOT=/home/shi/.dotnet STS2_GAMEBIN=/home/shi/project/sts2ai/gamebin/v0.107.1
exec /home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3 -u eval/stratsearch/credit_assignment/collect_trace.py
