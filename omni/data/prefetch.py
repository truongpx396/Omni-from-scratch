# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import queue
import threading

from omni.core.device import DEVICE


class Prefetcher:
    """Wrap a data source: a background thread prepares the next batches while the model trains."""

    def __init__(self, data, depth=2):
        self.data, self.depth, self.queues = data, depth, {}
        self.meta = getattr(data, "meta", None)

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """Same as data.get_batch, but the batch is usually ready already."""
        key = (split, batch_size, seq_len, str(device))
        if key not in self.queues:
            self.queues[key] = queue.Queue(maxsize=self.depth)
            threading.Thread(target=self._fill, args=key, daemon=True).start()
        return self.queues[key].get()

    def _fill(self, split, batch_size, seq_len, device):
        """Keep one queue full; the thread ends when the program ends."""
        q = self.queues[(split, batch_size, seq_len, device)]
        while True:
            q.put(self.data.get_batch(split, batch_size, seq_len, device))
