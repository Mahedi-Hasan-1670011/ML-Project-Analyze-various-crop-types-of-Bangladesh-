import json, pathlib
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.splitlines(True)})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(True)})
md("# SPAS Crop Project - Kaggle run (self-contained)\nOnly input needed: a Kaggle dataset containing `SPAS-Dataset-BD.csv`. Then Run All.")
code("import glob, os, shutil\nc = glob.glob('/kaggle/input/**/SPAS-Dataset-BD.csv', recursive=True)\nprint(c); assert c, 'Add the SPAS CSV dataset as input'\nos.makedirs('/kaggle/working/proj/data/raw', exist_ok=True)\nos.makedirs('/kaggle/working/proj/src', exist_ok=True)\nshutil.copy(c[0], '/kaggle/working/proj/data/raw/SPAS-Dataset-BD.csv')\nos.chdir('/kaggle/working/proj')")
code("import importlib\nfor p in ['xgboost','lightgbm','tabulate']:\n    try: importlib.import_module(p)\n    except ImportError: print('installing', p); os.system(f'pip -q install {p}')")
for f in ["common","clustering_algos","run_classification","run_regression","run_clustering","train_final"]:
    code(f"%%writefile src/{f}.py\n"+pathlib.Path(f"src/{f}.py").read_text(encoding="utf-8-sig"))
show = lambda pre: code(f"import glob\nfrom IPython.display import Image, display\nfor f in sorted(glob.glob(\"results/figures/{pre}_*.png\")):\n    print(f); display(Image(f))")
for s, pre in [("run_classification","clf"),("run_regression","reg"),("run_clustering","clu")]:
    code(f"!python -u src/{s}.py"); show(pre)
code("!python -u src/train_final.py")
code("import pandas as pd\nfor f in ['classification','regression','clustering']:\n    print(f.upper()); display(pd.read_csv(f'results/tables/{f}_results.csv').round(4))")
code("!cd /kaggle/working/proj && zip -r -q /kaggle/working/results_and_models.zip results models data/processed\nprint('Download results_and_models.zip from the Output tab')")
json.dump({"cells":cells,"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":4},open("SPAS_Kaggle_Run.ipynb","w"),indent=1)

