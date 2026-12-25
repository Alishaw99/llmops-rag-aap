
import os
import yaml
from pathlib import Path
from src.config.config_types import Params
import pprint


# define the paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PARAMS_PATH = ROOT_DIR / "param.yaml"

# load the config file
def load_config(params_path: Path | str):
    with open(params_path, "r") as file:
        yaml_config = yaml.safe_load(file)
        
        if os.getenv("RAG_EVALUATION_MODE"):
            yaml_config["evaluation"]["mode"] = os.environ["RAG_EVALUATION_MODE"]
        # validate the params
        params_config = Params.model_validate(obj=yaml_config,
                              strict=True)
        return params_config
    
params_config = load_config(PARAMS_PATH)
if __name__ == "__main__":
    pprint.pprint(params_config.model_dump(), sort_dicts=False)
