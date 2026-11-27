"""Configuration object: the keys of a yaml file exposed as attributes (cfg.seq_len, cfg.patch_len, ...).

Values are kept as written in the yaml file (e.g. weight_dir: None stays the string "None", as the training loop
expects). A missing key raises AttributeError, so that the code can read optional keys with getattr(cfg, key, default).
Keys can be overridden at run time (main.py --set key=value).
"""
import yaml


class Config:
    def __init__(self, cfg_path=None, **kwargs):
        d = {}
        if cfg_path is not None:
            with open(cfg_path, encoding="utf-8") as f:
                d = yaml.safe_load(f) or {}
        d.update(kwargs)
        for k, v in d.items():
            setattr(self, k, v)

    def to_dict(self):
        return dict(vars(self))

    def __repr__(self):
        return f"Config({len(vars(self))} keys)"
