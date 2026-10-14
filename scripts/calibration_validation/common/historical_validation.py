"""Load the frozen E40/E41 checkers through the current filesystem layout."""
import importlib.util
import sys

from configs.contracts import ROOT, resolve_runtime_path
from scripts.calibration_validation.common import mla_refine_eval_e40


def _load(name, relative):
    path = resolve_runtime_path(ROOT / relative)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.modules.setdefault("mla_refine_eval_e40", mla_refine_eval_e40)
previous = _load("independent_validation_e40", "tmp/calibration/20261010_mla_refinement_e40/eval/independent_validation_e40.py")
# Compare equivalent physical paths without editing the source packets' strings.
previous.pathnorm = lambda value: str(resolve_runtime_path(str(value)).resolve()).casefold()
checker = _load("independent_validation_e41", "tmp/calibration/20261010_mla_components_e41/validation/independent_validation_e41.py")
checker.ROOT = resolve_runtime_path(checker.ROOT)
checker.E40CHECK = resolve_runtime_path(checker.E40CHECK)
paired_statistics = checker.paired_statistics
