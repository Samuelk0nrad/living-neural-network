"""Protect the lab from accidentally growing a dense model over 49,152 inputs."""


def check_camera(brain):
    """Check before any port is attached. An outer learner could see all the
    pixels even if its own inner brain knows how to compress a picture.
    """
    from .brains.senses import Senses
    from .layers import Layer

    while brain is not None:
        if isinstance(brain, Senses) or getattr(brain, "accepts_large_images", False):
            return
        # A plain wrapper forwards attach unchanged. A layer that consumes the
        # picture before a front end would allocate its own full-sized model.
        if type(brain).attach is Layer.attach:
            brain = brain.inner
            continue
        if type(brain).__module__ in {"lab.brains.noise", "lab.brains.tumble"}:
            return  # neither stores a model of its inputs
        raise ValueError(
            "The colour camera has 49,152 values per frame. Use a picture front end "
            "such as stack, eyes or senses before attaching this sensor."
        )
