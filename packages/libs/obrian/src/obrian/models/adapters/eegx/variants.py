"""EEG-X task-variant adapters (STEW, DREAMER, TUEV Emotiv checkpoints).

Same conversion pipeline as the TUAB adapter; only the checkpoint file,
SHA-256 digest, montage and manifest differ. Montage/digest mapping follows
braindecode's ``convert_eegx.py``: STEW and DREAMER were fitted on the
14-site EPOC montage, TUEV on the 19-site TUH montage.
"""

from obrian.models.adapters.eegx.adapter import EegxAdapter

_EPOC = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()


class EegxStewAdapter(EegxAdapter):
    """EEG-X STEW (affective state) fine-tuned encoder, EPOC montage."""

    _weight_name = "model_best.pth"
    _sha256 = "a563691c752cea8a82d48e4353a6a1e1913c64d064f7d254a1b13e6d5f5b081f"
    _montage = "epoc"
    _montage_names = _EPOC


class EegxDreamerAdapter(EegxAdapter):
    """EEG-X DREAMER (emotion) fine-tuned encoder, EPOC montage."""

    _weight_name = "model_best.pth"
    _sha256 = "15a7e740a0ffb292824d1db58254ef23a80129b77f31b765d24bf8d2e0233de0"
    _montage = "epoc"
    _montage_names = _EPOC


class EegxTuevAdapter(EegxAdapter):
    """EEG-X TUEV (TUH EEG events) fine-tuned encoder, TUH montage."""

    _weight_name = "model_best.pth"
    _sha256 = "00265fbcc9162a4f3a399da45750321ed7dd71298a8e901c3527bdf6b8140962"
    _montage = "tuh"
