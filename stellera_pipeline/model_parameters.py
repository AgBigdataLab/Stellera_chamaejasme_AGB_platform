"""Frozen runtime parameters for the bundled segmentation and biomass models."""

from copy import deepcopy
import hashlib
from pathlib import Path


SEGMENTATION_CONFIG = {
    "architecture": "BC-DCA-RF-DETR-Seg-Large-v1",
    "resolution": 672,
    "boundary_points": 2,
    "boundary_radii": [0.75, 1.0],
    "boundary_residual_scale": 0.25,
    "boundary_logit_bias": -4.0,
    "module_source_sha256": "f286f1e0617016e52d2e4dca5093998df23b5a1db3e8029ed8394ebca37db28a",
}
SEGMENTATION_CALIBRATION = {
    "checkpoint_sha256": "3549e83d50cca65c95a1c6f63c3ba09504c74d56bcf5d0510e2ee9e2670405e3",
    "confidence_threshold": 0.4847565293312073,
    "native_postprocessing": {
        "num_select": 100,
        "additional_mask_nms": False,
        "mask_logit_cutoff": 0.0,
    },
}
BIOMASS_MODEL_SHA256 = "74d7220f0ea01415218dea24ae616ecc7fc414c54dd257d5f4929d05c0d56527"
BIOMASS_FEATURES = (
    "\u682a\u9ad8(cm)",
    "\u4f53\u7d20\u5360\u636e\u4f53\u79ef\u6307\u6570(cm3)",
    "\u51a0\u5e45\u957f(cm)",
    "\u51a0\u5e45\u5bbd(cm)",
    "\u9ad8\u5ea6\u53d8\u5f02\u7cfb\u6570",
    "\u51a0\u5c42\u6295\u5f71\u586b\u5145\u7387",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def segmentation_settings(weight, module_source):
    if (file_sha256(weight) != SEGMENTATION_CALIBRATION["checkpoint_sha256"]
            or file_sha256(module_source) != SEGMENTATION_CONFIG["module_source_sha256"]):
        raise ValueError("Segmentation checkpoint and BC-DCA source do not match the built-in model parameters")
    return deepcopy(SEGMENTATION_CONFIG), deepcopy(SEGMENTATION_CALIBRATION)


def validate_biomass_artifact(weight):
    digest = file_sha256(weight)
    if digest != BIOMASS_MODEL_SHA256:
        raise ValueError("The biomass artifact does not match the built-in six-trait Allometric-TabPFN model")
    return digest
