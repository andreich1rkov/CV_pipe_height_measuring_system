from collections import deque
import numpy as np

class HeightStabilizer:
    def __init__(self, buffer_n=20, delta_stab_mm=1.0):
        self.buffer_n = buffer_n
        self.delta_stab = delta_stab_mm
        self.buffers = {}

    def update(self, track_id, height_mm):
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.buffer_n)
        buf = self.buffers[track_id]
        buf.append(height_mm)

        if len(buf) == self.buffer_n:
            R_B = max(buf) - min(buf)
            if R_B <= self.delta_stab:
                stable_height = float(np.mean(buf))
                buf.clear()
                return stable_height, True
        return None, False

    def remove_stale(self, active_ids):
        stale = [tid for tid in self.buffers if tid not in active_ids]
        for tid in stale:
            del self.buffers[tid]