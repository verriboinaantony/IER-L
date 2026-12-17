"""Compatibility shim: lets the 2023 APTM / RaSa model code (written for transformers 4.8) run with a newer
transformers (we used 4.36.2, see requirements_aptm.txt). Import it before importing that code; it does not change any third-party file.
"""
import transformers
import transformers.file_utils as _fu
import transformers.modeling_utils as _mu

# 1) documentation decorators changed their arguments -> make them do nothing
_noop_deco = lambda *a, **k: (lambda f: f)
for _name in ['add_code_sample_docstrings', 'add_start_docstrings',
              'add_start_docstrings_to_model_forward', 'replace_return_docstrings']:
    setattr(_fu, _name, _noop_deco)

# 2) helper functions moved from modeling_utils to pytorch_utils
try:
    from transformers import pytorch_utils as _pu
    for _name in ['apply_chunking_to_forward', 'find_pruneable_heads_and_indices', 'prune_linear_layer']:
        if not hasattr(_mu, _name) and hasattr(_pu, _name):
            setattr(_mu, _name, getattr(_pu, _name))
except ImportError:
    pass
