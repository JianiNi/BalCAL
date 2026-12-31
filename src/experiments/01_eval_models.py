import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.eval_utils import eval_test_data
import os
from argparse import ArgumentParser
import json
from src.utils.utils import load_model
import torch
from lightning.pytorch import seed_everything

parser = ArgumentParser()
parser.add_argument("--save_file_name", type=str, default="")
parser.add_argument("--model_name_file", type=str, default="")
args = parser.parse_args()

seed = 1
if args.save_file_name == "":
    raise Exception("Oops you did not provide a save_file_name!")
if args.model_name_file == "":
    raise Exception("Oops you did not provide a model_name_file!")
batch_size=512

os.makedirs("./eval_table_metrics", exist_ok=True)
output = Path("eval_table_metrics") / (args.save_file_name + ".json")
results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
with open("./eval_path_files/"+args.model_name_file+'.txt', "r", encoding="utf-8-sig") as fp:
    model_paths = [line.strip() for line in fp if line.strip()]
if not model_paths:
    parser.error("No checkpoint paths were provided")

if torch.cuda.is_available():
    device = 'cuda:0'
else:
    device = 'cpu'

for model_path in model_paths:
    seed_everything(seed, workers=True)
    model_name = Path(model_path).stem
    if model_name in results:
        raise ValueError("Duplicate checkpoint basename: " + model_name)
    print("===============================")
    print(model_name)
    if len(model_name.split("_")) < 2 or model_name.split("_")[0] not in {"CIFAR10", "CIFAR100", "SVHN"}:
        raise ValueError("Keep the original <dataset>_BalCAL_...ckpt filename")
    dataset = model_name.split("_")[0]
    model_type = model_name.split("_")[1]
    results[model_name] = {}
    model = load_model(name=model_type, dataset=dataset, path=model_path, device=device)

    model.eval() 
    model = model.to(device)
    print("==================eval_test_data==================")
    ece_calc, mce_calc, aece_calc, cece_calc, acc, conf, nll_value, brier_score = eval_test_data(model, dataset=dataset, batch_size=batch_size, device=device)
    results[model_name]['clean_accuracy'] = acc.to("cpu").numpy().tolist()
    results[model_name]['clean_confidence'] = conf.to("cpu").numpy().tolist()
    results[model_name]['ECE'] = ece_calc.to("cpu").numpy().tolist()*100
    results[model_name]['MCE'] = mce_calc.to("cpu").numpy().tolist()*100
    results[model_name]['AECE'] = aece_calc.to("cpu").numpy().tolist()*100
    results[model_name]['CECE'] = cece_calc.to("cpu").numpy().tolist()*100
    results[model_name]['nll'] = nll_value
    results[model_name]['brier'] = brier_score
    print(results[model_name])

    # Save after each successful evaluation, keeping earlier runs intact.
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
    temp.replace(output)
