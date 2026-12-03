"""A plane owns a private stream of independently indexed geometry frames."""

from ...geometry_build.storage import FrameWriter


class PlaneRayArchive:
    def __init__(self, root, phase, plane, first_call):
        self.first_call = first_call
        self.writer = FrameWriter(root, f'{first_call:08d}_{phase}_p{plane:04d}.gds')
        self.stream = None

    def append(self, call, start, arrays):
        if self.stream is None:
            self.writer.root.mkdir(parents=True, exist_ok=True)
            # The leading ordinal is still uncommitted. A retry replaces any orphan.
            self.stream = self.writer.path.open('wb')
        logical = f'{call - self.first_call:08d}_{start}'
        frame = self.writer.write(logical, arrays, {}, write_manifest=False, stream=self.stream)['frame']
        return dict(file=frame['path'], offset=frame['offset'], bytes=frame['bytes'], sha256=frame['sha256'])

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
