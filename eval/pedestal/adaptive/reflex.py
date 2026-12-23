"""Bounded feedback in the simulation thread, independent of language inference."""
import numpy as np


class GripFeedback:
    def __init__(self, enabled=True):
        self.enabled=enabled
        self.reference=None
        self.bias=0.
        self.peak=0.
        self.correction=False

    def sample(self,phase,height,bilateral):
        # Track movement in the hand frame, not the commanded lift height.
        if not np.isfinite(height):
            raise ValueError('invalid hand-relative height')
        if phase in ('lift','transfer') and bilateral:
            if self.reference is None:
                self.reference=height
            self.reference=max(self.reference,height)
            lost=self.reference-height
            self.peak=max(self.peak,lost)
            if self.enabled and lost>.9:
                self.correction=True
        if self.correction and phase in ('lift','transfer','lower') and bilateral:
            self.bias=min(.003,self.bias+.0004)
        elif phase not in ('lift','transfer','lower'):
            self.bias=max(0.,self.bias-.0003)
        return self.bias
