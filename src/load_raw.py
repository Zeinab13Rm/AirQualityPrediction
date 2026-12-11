from pathlib import Path

from importlib.util import module_from_spec, spec_from_file_location


SCRIPT_DIR = Path(__file__).resolve().parent


def load_module():
    path = SCRIPT_DIR / "01_load_raw.py"
    spec = spec_from_file_location("load_raw_pipeline", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_module().main()