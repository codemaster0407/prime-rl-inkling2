import json
from pathlib import Path

from scope_rlvr.apps import Paths, load_app

paths = Paths(Path("/Users/awone/Drive/Repro_bundle_data/workspace"))
app = load_app("ag-intake-classifier", str(paths.apps_root))



# print(app.evaluate)
# print(app.instructions)
# print(f'--' * 30)
# print(app.cases)
