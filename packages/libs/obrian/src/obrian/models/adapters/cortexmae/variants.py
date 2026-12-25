"""CortexMAE atlas-variant adapters.

Same ``cortex_mae`` inference path as the base adapter; only the parcellation
(ROI count + atlas label) and the checkpoint file inside ``medarc/CortexMAE``
differ. All variants are ``input_space`` parcellated-timeseries checkpoints
with identical hyperparameters (patch_size=1, t_patch_size=4, 16 frames).
"""

from obrian.models.adapters.cortexmae.adapter import CortexMAEAdapter


class CortexMAESchaefer1000Adapter(CortexMAEAdapter):
    """CortexMAE pretrained on Schaefer-1000 parcellated BOLD."""

    _n_rois = 1000
    _atlas = "Schaefer-1000"
    _ckpt_name = "schaefer1000/schaefer1000_lr3e-4_1"


class CortexMAEA424Adapter(CortexMAEAdapter):
    """CortexMAE pretrained on A424 (subcortical-inclusive) parcellated BOLD."""

    _n_rois = 424
    _atlas = "A424"
    _ckpt_name = "subcortical/a424_lr3e-4_1"
