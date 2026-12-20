"""Protect the lab from accidentally growing a dense model over 49,152 inputs."""


def check_camera(brain, *, sample_count=49152, modality="image"):
    """Check before any port is attached. An outer learner could see all the
    pixels even if its own inner brain knows how to compress a picture.
    """
    from .brains.senses import Senses
    from .layers import Layer

    while brain is not None:
        accepts = "accepts_large_images" if modality == "image" else "accepts_large_audio"
        if isinstance(brain, Senses) or getattr(brain, accepts, False):
            return
        # A plain wrapper forwards attach unchanged. A layer that consumes the
        # picture before a front end would allocate its own full-sized model.
        if type(brain).attach is Layer.attach or getattr(brain, "forwards_images", False):
            brain = brain.inner
            continue
        if type(brain).__module__ in {"lab.brains.noise", "lab.brains.tumble"}:
            return  # neither stores a model of its inputs
        description = "colour camera" if modality == "image" else "microphone"
        raise ValueError(
            f"The {description} has {sample_count:,} values per frame. Use a sensory "
            "front end such as stack, eyes or senses before attaching this sensor."
        )
