"""A plane owns a private stream of independently indexed geometry frames."""

from ...geometry_build.storage import FrameWriter


class PlaneRayArchive:
    def __init__(self, root, phase, plane, first_call, committed_bytes):
        self.first_call = first_call
        self.writer = FrameWriter(root, f'{first_call:08d}_{phase}_p{plane:04d}.gds')
        self.committed_bytes = committed_bytes
        self.stream = None

    def append(self, call, start, arrays):
        if self.stream is None:
            self.writer.root.mkdir(parents=True, exist_ok=True)
            # Replaying a partially committed plane retains its published prefix.
            # A failed batch may have left trailing bytes after the last frame.
            end = self.committed_bytes.get(self.writer.path.name, 0)
            self.stream = self.writer.path.open('r+b' if end else 'wb')
            self.stream.truncate(end)
            self.stream.seek(end)
        logical = f'{call - self.first_call:08d}_{start}'
        frame = self.writer.write(logical, arrays, stream=self.stream)['frame']
        return dict(file=frame['path'], offset=frame['offset'], bytes=frame['bytes'], sha256=frame['sha256'])

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
