"""Single writer for the worker protocol. HTTP clients never own a GPU turn."""
from collections import deque
from dataclasses import dataclass, field
import os
import queue
import threading
import time


WIDTH = 4
ALIGNMENT = 128


@dataclass(eq=False)
class Request:
    params: tuple
    reuse: bool
    images: tuple
    replies: queue.Queue = field(default_factory=lambda: queue.Queue(16))
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)
    slot: int = -1
    base: int = 0
    sent: bool = False
    count: int = 0
    remaining: int = 0
    admitted: float = 0.
    times: list = field(default_factory=list)

    @property
    def extent(self):
        n = len(self.params[0])+self.params[1]
        return (n+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT


def reserve(job, active, capacity):
    """First fit in the shared compressed history. Never displace live rows."""
    free = set(range(WIDTH))
    base = 0
    for other in sorted(active, key=lambda x:x.base):
        free.remove(other.slot)
        if base+job.extent > other.base:
            base = max(base, other.base+other.extent)
    if not free or base+job.extent > capacity:
        return False
    job.slot = min(free)
    job.base = base
    job.remaining = len(job.params[0])
    job.admitted = time.monotonic()
    return True


class Scheduler:
    def __init__(self, proc, reader, capacity):
        self.batch = int(os.getenv("REDGUM_BATCH_CLIENTS", "1"))
        self.rows = int(os.getenv("REDGUM_BATCH_ROWS", "6"))
        if not 1 <= self.batch <= WIDTH or not 0 <= self.rows <= 6:
            raise ValueError("invalid batch parameters")
        self.profiling = os.getenv("REDGUM_PROFILE_TIME") == "1"
        self.writer = proc.stdin
        self.reader = reader
        self.capacity = capacity
        self.waiting = deque()
        self.live = deque()
        self.wake = threading.Condition()
        self.shutdown = False
        self.failure = None
        self.thread = threading.Thread(target=self._run, name="redgum-scheduler", daemon=True)
        self.thread.start()

    def close(self):
        with self.wake:
            self.shutdown = True
            self.wake.notify_all()
        self.thread.join(timeout=5)

    def generate(self, request, emit, reuse, images):
        job = Request(request, reuse, images)
        with self.wake:
            if self.shutdown:
                raise RuntimeError("worker unavailable")
            if len(self.waiting)+len(self.live) >= WIDTH:
                raise RuntimeError("worker at capacity")
            self.waiting.append(job)
            self.wake.notify_all()
        try:
            while True:
                try:
                    packet = job.replies.get(timeout=1)
                except queue.Empty:
                    if self.shutdown:
                        raise RuntimeError("worker unavailable") from self.failure
                    continue
                with self.wake:
                    self.wake.notify_all()
                tokens, result = packet
                for token in tokens:
                    if token != 1:
                        emit(token)
                if result:
                    return result
        finally:
            job.cancel.set()
            with self.wake:
                self.wake.notify_all()

    def _run(self):
        try:
            while True:
                with self.wake:
                    job = self._select()
                    if job is None:
                        return
                    # Decode in bounded groups. Let cold requests consume the
                    # full prompt chunk when no stream needs a decode turn.
                    chunk = 1024 if any(x.count for x in self.live if x is not job) else 16384
                    group = self._batch(job)
                if len(group) > 1:
                    print("group", len(group), max(len(group), self.rows), *(x.slot for x in group),
                          file=self.writer, flush=True)
                    replies = [self._reply(x, self._read()) for x in group]
                else:
                    replies = [self._turn(job, chunk)]
                with self.wake:
                    for x, (finished, packet) in zip(group, replies):
                        if finished:
                            self.live.remove(x)
                        if packet is not None:
                            x.replies.put_nowait(packet)
        except Exception as error:
            with self.wake:
                self.shutdown = True
                self.failure = error
                self.wake.notify_all()
            raise

    def _batch(self, job):
        def eligible(x):
            return x.count and not x.params[2] and not x.cancel.is_set() and not x.replies.full()
        group = [job]
        if self.batch > 1 and eligible(job):
            # Only group adjacent decode turns. A waiting prefill, sampling
            # request or cancellation keeps its place in the rotation.
            while len(group) < min(self.batch, len(self.live)) and eligible(self.live[0]):
                group.append(self.live[0])
                self.live.rotate(-1)
            if len(group) == len(self.live):
                # Rotate the first claim on any spare draft rows.
                self.live.rotate(-1)
        return group

    def _select(self):
        while not self.shutdown:
            # FIFO admission prevents indefinite starvation of large jobs.
            while self.waiting:
                job = self.waiting[0]
                if job.cancel.is_set():
                    self.waiting.popleft()
                    continue
                if not reserve(job, self.live, self.capacity):
                    break
                self.live.append(self.waiting.popleft())
            for _ in range(len(self.live)):
                job = self.live[0]
                self.live.rotate(-1)
                if job.cancel.is_set() or not job.replies.full():
                    return job
            self.wake.wait()
        return None

    def _read(self):
        line = self.reader.readline()
        if not line:
            raise RuntimeError("worker closed response pipe")
        return line.split()

    def _turn(self, job, chunk):
        slot = job.slot
        ids, limit, temp, top_p, seed = job.params
        if job.cancel.is_set():
            if job.sent:
                print("cancel", slot, file=self.writer, flush=True)
                if self._read() != ["cancelled", str(slot)]:
                    raise RuntimeError("cancellation mismatch")
            return True, None
        if not job.sent:
            job.sent = True
            meta = [len(job.images)] if job.images else []
            for pos, img in job.images:
                meta.extend((pos, img.h, img.w, img.digest))
            print("begin", slot, job.base, int(job.reuse), chunk, len(ids), limit, temp, top_p,
                  seed, *ids, *meta, file=self.writer, flush=True)
        else:
            print("advance", slot, chunk, file=self.writer, flush=True)
        fields = self._read()
        while fields[0] == "patch":
            index = int(fields[1])
            if not 0 <= index < len(job.images) or job.count:
                raise RuntimeError("unexpected image patch")
            self.writer.buffer.write(job.images[index][1].data)
            self.writer.buffer.flush()
            fields = self._read()
        return self._reply(job, fields)

    def _reply(self, job, fields):
        slot = job.slot
        ids, limit = job.params[:2]
        if len(fields) < 3 or fields[1] != str(slot):
            raise RuntimeError("response slot mismatch")
        if fields[0] == "prefill":
            left = len(ids)-int(fields[2])
            if job.count or not 0 < left < job.remaining:
                raise RuntimeError("invalid prefill boundary")
            job.remaining = left
            return False, None
        if fields[0] != "tokens":
            raise RuntimeError("unexpected response type")
        tokens = list(map(int, fields[2:]))
        job.count += len(tokens)
        if self.profiling:
            job.times.append((time.monotonic(), job.count))
        if (len(tokens)>6 or job.count>limit or 1 in tokens[:-1] or
                any(t<0 or t>=129280 for t in tokens)):
            raise RuntimeError("invalid output group")
        if tokens[-1] != 1 and job.count < limit:
            return False, (tokens, None)
        data = self._read()
        if len(data) != 4 or data[0] != "time":
            raise RuntimeError("missing timing record")
        timing = dict(prompt_seconds=float(data[1]), decode_seconds=float(data[2]),
                      cache_n=int(data[3]), queue_seconds=job.admitted-job.created)
        if self.profiling:
            timing["local_token_groups"] = job.times
        result = job.count, "stop" if tokens[-1]==1 else "length", timing
        return True, (tokens, result)
