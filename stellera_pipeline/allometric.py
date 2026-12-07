"""Six-trait inference for the frozen allometric scaffold and TabPFN correction."""

import numpy as np


SOURCE_FEATURES = ["H_cm", "Vvox_cm3", "L_cm", "W_cm", "CVH", "F_c"]
ARCHITECTURE_FEATURES = ["Q1", "Q2", "ZC", "ZV", "F_c"]


class AllometricTabPFN:
    n_features_in_ = 6

    def __init__(self, bundle):
        if not isinstance(bundle, dict) or bundle.get("kind") != "ArchitectureHybrid":
            raise ValueError("Expected a complete Allometric-TabPFN model bundle")
        if bundle.get("source_features") != SOURCE_FEATURES:
            raise ValueError("Allometric-TabPFN requires the fixed six-trait input order")
        if bundle.get("architecture_features") != ARCHITECTURE_FEATURES:
            raise ValueError("Unsupported Allometric-TabPFN correction inputs")
        encoder = bundle["base"]["encoder"]
        self.coefficients = np.asarray(encoder["coefficients_CV"], dtype=float)
        self.sd = np.asarray(encoder["sd_CV"], dtype=float)
        self.center = float(encoder["center_logS"])
        self.scaffold = np.asarray(bundle["base"]["modulated"], dtype=float)
        self.smearing = float(bundle["smearing"])
        self.regressor = bundle["regressor"]
        if (self.coefficients.shape != (4, 2) or self.sd.shape != (2,)
                or self.scaffold.shape != (6,) or not np.isfinite(self.coefficients).all()
                or not np.isfinite(self.scaffold).all() or not np.isfinite(self.sd).all()
                or np.any(self.sd <= 0) or not np.isfinite(self.center)
                or not np.isfinite(self.smearing) or self.smearing <= 0):
            raise ValueError("Invalid Allometric-TabPFN transformation parameters")
        if getattr(self.regressor, "n_features_in_", 5) != 5:
            raise ValueError("Allometric-TabPFN residual regressor must accept five derived coordinates")

    def predict(self, values):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected six traits: H, Vvox, L, W, CVH, Fc")
        if not np.isfinite(x).all() or np.any(x <= 0) or np.any(x[:, 5] > 1):
            raise ValueError("Allometric-TabPFN traits must be finite and positive; Fc must be <=1")
        if not len(x):
            return np.empty(0, dtype=float)
        log_h, log_l, log_w = np.log(x[:, [0, 2, 3]]).T
        log_s = (log_h+log_l+log_w)/3
        q1, q2 = log_h-(log_l+log_w)/2, log_l-log_w
        geometry = np.column_stack((np.ones(len(x)), log_s, q1, q2))
        z = (np.log(x[:, [4, 1]])-geometry @ self.coefficients)/self.sd
        centered = log_s-self.center
        scaffold = np.column_stack((np.ones(len(x)), centered, q1, q2, z[:, 0], centered*z[:, 0]))
        architecture = np.column_stack((q1, q2, z, x[:, 5]))
        residual = np.asarray(self.regressor.predict(architecture), dtype=float).reshape(-1)
        if residual.shape != (len(x),) or not np.isfinite(residual).all():
            raise ValueError("Invalid Allometric-TabPFN residual prediction")
        with np.errstate(over="raise", invalid="raise"):
            prediction = np.exp(scaffold @ self.scaffold+residual)*self.smearing
        if not np.isfinite(prediction).all():
            raise ValueError("Invalid Allometric-TabPFN biomass prediction")
        return prediction
