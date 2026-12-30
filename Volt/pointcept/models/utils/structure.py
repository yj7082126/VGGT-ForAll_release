"""Pointcept's batch container without unused sparse-convolution or serialization methods."""

from addict import Dict
from .misc import offset2batch, batch2offset


class Point(Dict):
    """Keep the original dictionary and batch/offset initialization used by Volt."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # If one of "offset" or "batch" do not exist, generate by the existing one
        if "batch" not in self.keys() and "offset" in self.keys():
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self.keys() and "batch" in self.keys():
            self["offset"] = batch2offset(self.batch)
