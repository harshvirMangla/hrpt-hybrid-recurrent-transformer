#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$SCRIPT_DIR/setup.log"
DATA_DIR="$HOME/hrpt_data"
RESULTS_DIR="$HOME/hrpt_results"

nohup bash -c "
source /apps/compilers/anaconda3/etc/profile.d/conda.sh
conda activate hrpt

cd \"$SCRIPT_DIR\"

echo 'Step 1: preparing data'
python3 prepare_data.py --data-dir \"$DATA_DIR\"
if [ \$? -ne 0 ]; then echo 'ERROR: prepare_data.py failed'; exit 1; fi

echo ''
echo 'Step 2: dry run'
python3 train_hrpt.py --dry-run --data-dir \"$DATA_DIR\" --results-dir \"$RESULTS_DIR\"
if [ \$? -ne 0 ]; then echo 'ERROR: dry run failed'; exit 1; fi

echo ''
echo 'Step 3: submitting job'
JOB_ID=\$(qsub job_hrpt.pbs)
echo \"Submitted: \$JOB_ID\"
qstat -u \$(whoami)
echo ''
echo 'Done. Training is running inside PBS.'
" > "$LOG" 2>&1 &

echo "Background PID: $!"
echo "Monitor setup:    tail -f $LOG"
echo "Monitor training: watch -n 30 cat $RESULTS_DIR/logs/state.json"