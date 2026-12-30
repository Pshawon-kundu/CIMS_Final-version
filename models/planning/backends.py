"""Access existing production models; never run the lexical fallback."""


def shared_encoder():
    from models.nli_inference import _get_mpnet_encoder
    encoder = _get_mpnet_encoder()
    require_semantic(encoder)
    return encoder


def require_semantic(encoder):
    if encoder.fallback_used():
        raise RuntimeError("Planning diagnostics require MPNet; lexical fallback refused")
    return encoder
