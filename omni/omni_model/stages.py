# GENERATED from chapters/ch20_omni/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch20_omni (see its README for the explanation)."""

CURRICULUM = {
    "S1": {"trains": ["lm"], "data": ["text"]},
    "S2": {"trains": ["connectors"], "data": ["image", "audio"]},
    "S3": {"trains": ["all"], "data": ["text", "image", "audio", "video"]},
    "S4": {"trains": ["all"], "data": ["chat", "image", "audio", "video"]},
    "S5": {"trains": ["talker"], "data": ["spoken answers"]},
}


def set_trainable(model, trains):
    """Freeze everything, then unfreeze the parts named: 'lm', 'connectors' or 'all'."""
    model.requires_grad_("all" in trains)
    if "lm" in trains:
        model.lm.requires_grad_(True)
    if "connectors" in trains:
        model.connectors.requires_grad_(True)
    return model


def trainable_share(model):
    """Share of the parameters that will be trained."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad) / sum(p.numel() for p in params)
