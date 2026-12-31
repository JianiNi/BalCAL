export PYTHONPATH=$PWD
echo "!!Evaluating model!!"

python3 src/experiments/01_eval_models.py \
    --save_file_name "${1:-cifar10}" \
    --model_name_file "${2:-models}"
