"""One inference thread per CUDA device, one private pipe per simulator worker."""
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import threading
import time
import traceback

import subprocess
import numpy as np
import torch
from agents import inference
from nextgen.sampling import distribution, payment_distribution
from nextgen.v2_ppo_train import CARD_KEYS


def attach(endpoints):
    torch.set_num_threads(1)
    inference.rollout_pipe = endpoints.get(timeout=60)


def collate(items):
    # Both entity/action lengths and the number of targets can differ.
    for key in dict.fromkeys(k for row in items for k in row):
        if key in ("pay_data","pay_keep"):
            pay_width = next(row["pay_data"].shape[1] for row in items if "pay_data" in row)
            arrays = []
            for row in items:
                n = len(row["act_keep"])
                if key in row:
                    arrays.append(row[key])
                elif key == "pay_keep":
                    arrays.append(row["act_keep"])
                else:
                    identity = np.zeros((n, pay_width), dtype=np.float32)
                    identity[:,0] = np.arange(n)
                    identity[:,2:] = -1
                    arrays.append(identity)
        elif key in ("option_vectors","retained","public_step"):
            width = {"option_vectors":512, "retained":8, "public_step":43}[key]
            arrays = [row[key] if key in row else np.zeros((len(row["act"]),width),dtype=np.float32)
                      for row in items]
        else:
            arrays = [row[key] for row in items]
        if len(arrays) == 1:
            yield key, torch.from_numpy(arrays[0][None])
            continue
        shape = tuple(map(max, zip(*(a.shape for a in arrays))))
        padded = np.zeros((len(items), *shape), dtype=arrays[0].dtype)
        for i, array in enumerate(arrays):
            padded[i][tuple(slice(n) for n in array.shape)] = array
        yield key, torch.from_numpy(padded)


class DeviceServer:
    def __init__(self, device, pipes, limit, delay):
        self.device, self.pipes = device, pipes
        self.limit, self.delay = limit, delay
        self.models = OrderedDict()
        self.capacity = 6
        self.tables = {}
        self.generators = defaultdict(OrderedDict)
        self.adapt = None
        self.tuned_table = None
        self.stop = threading.Event()
        self.stats = Counter()
        self.thread = threading.Thread(target=self.serve, daemon=True)

    def load(self, key):
        if key not in self.models:
            path, stamp, size = key
            stat = Path(path).stat()
            if (stat.st_mtime_ns, stat.st_size) != (stamp, size):
                raise RuntimeError('rollout checkpoint changed')
            started = time.perf_counter()
            if self.device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(self.device)
                self.capacity = 6 if free >= 1024**3 else 3
            while len(self.models) >= self.capacity:
                old, _model = self.models.popitem(last=False)
                del _model
                self.tables.pop(old, None)
                self.stats["evictions"] += 1
            self.models[key] = inference._load_policy(path, self.device, 42)
            self.stats["load_ms"] += round((time.perf_counter()-started)*1000, 1)
            self.stats['loads'] += 1
        self.models.move_to_end(key)
        return self.models[key]

    def features(self, key, catalog):
        if self.adapt is not None and self.adapt.uses_tuned(key[0]):
            if self.tuned_table is None:
                self.tuned_table = self.adapt.catalog.features.to(self.device)
            return self.tuned_table
        # A historical rival must keep its own encoder even when loaded second.
        if key not in self.tables:
            self.tables[key] = catalog.features.to(self.device)
        return self.tables[key]

    @torch.inference_mode()
    def predict(self, key, requests):
        model, catalog = self.load(key)
        table = self.features(key, catalog)
        start = time.perf_counter()
        rows = [r[-1] for r in requests]
        x = {k: v.to(self.device, non_blocking=True) for k,v in collate(rows)}
        for k in CARD_KEYS.intersection(x):
            x[k] = table[x[k].squeeze(-1).long()]
        scores = model(**x)[0].float()
        # Keep the original candidate count and a private RNG per game and seat.
        picks = []
        for i, (pipe, token, seed, top_p, row) in enumerate(requests):
            streams = self.generators[pipe]
            if token not in streams:
                # Each synchronous worker runs one duel with at most two seats.
                streams[token] = torch.Generator(device=self.device).manual_seed(seed)
                if len(streams) > 2:
                    streams.popitem(last=False)
            streams.move_to_end(token)
            n = len(row.get("pay_keep",row['act_keep']))
            logits = scores[i:i+1,:n]
            if top_p == 1:
                prob = logits.softmax(-1)
            elif "pay_data" in row and hasattr(model,"dice_projection"):
                prob = payment_distribution(logits,x["pay_keep"][i:i+1,:n],
                                            x["pay_data"][i:i+1,:n,0].long(),
                                            x["act_keep"][i:i+1],top_p)
            else:
                prob = distribution(logits,x.get("pay_keep",x["act_keep"])[i:i+1,:n],top_p=top_p)
            idx = torch.multinomial(prob, 1, generator=streams[token])
            picks.append(torch.cat((idx.float(),prob.gather(1,idx).log()),1))
        result = torch.cat(picks).tolist()
        self.stats['max_batch'] = max(self.stats['max_batch'],len(rows))
        self.stats.update(requests=len(rows), forwards=1, ms=round((time.perf_counter()-start)*1000,2))
        return [(int(idx), logp) for idx,logp in result]

    def serve(self):
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
        while not self.stop.is_set():
            ready = wait(self.pipes, .1)
            if not ready:
                continue
            if len(ready) < min(self.limit,len(self.pipes)) and self.delay:
                time.sleep(self.delay)
                ready = wait(self.pipes, 0)
            groups = defaultdict(list)
            for pipe in ready:
                key, *payload = pipe.recv()
                groups[key].append((pipe,*payload))
            for key, group in groups.items():
                for start in range(0, len(group), self.limit):
                    requests = group[start:start+self.limit]
                    try:
                        replies = self.predict(key, requests)
                    except Exception:
                        replies = [traceback.format_exc()] * len(requests)
                    for request, reply in zip(requests, replies):
                        request[0].send(reply)
            if self.stats['requests'] >= 1000:
                self.report()

    def report(self):
        stats = self.stats
        if stats['forwards']:
            info = dict(device=str(self.device), **stats, mean_batch=round(stats['requests']/stats['forwards'],2))
            if self.device.type == 'cuda':
                try:
                    info['gpu_util_pct'] = torch.cuda.utilization(self.device)
                except (ImportError, RuntimeError, OSError, AttributeError):
                    try:
                        output = subprocess.check_output([
                            'nvidia-smi', '-i', 'GPU-' + str(torch.cuda.get_device_properties(self.device).uuid).removeprefix('GPU-'),
                            '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                            timeout=2, stderr=subprocess.DEVNULL)
                        info['gpu_util_pct'] = int(output)
                    except (AttributeError, ValueError, OSError, subprocess.SubprocessError):
                        info['gpu_util_pct'] = None
                info['peak_mb'] = torch.cuda.max_memory_allocated(self.device)//2**20
            print('inference', info, flush=True)
            self.stats.clear()


@contextmanager
def rollout_pool(workers, initializer, *, limit=1, wait_ms=1, devices=None, adapt=None):
    ctx = mp.get_context('spawn')
    if adapt is not None and limit < 2:
        raise ValueError("adaptation requires indexed rollout workers")
    if limit == 1:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=initializer) as pool:
            yield pool
        return
    if devices is None:
        devices = [torch.device('cuda', i) for i in range(torch.cuda.device_count())]
    if not devices or limit < 2 or wait_ms < 0 or workers < 1:
        raise ValueError('invalid rollout configuration')
    endpoints = ctx.Queue()
    pairs = [ctx.Pipe() for _ in range(workers)]
    for _, client in pairs:
        endpoints.put(client)
    servers = [DeviceServer(device,[p[0] for p in pairs[i::len(devices)]],limit,wait_ms/1000)
               for i,device in enumerate(devices[:workers])]
    for server in servers:
        server.adapt = adapt
        server.thread.start()
    try:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=attach, initargs=(endpoints,)) as pool:
            yield pool
    finally:
        for server in servers:
            server.stop.set()
            server.thread.join()
            server.report()
        for pair in pairs:
            for pipe in pair:
                pipe.close()
        endpoints.close()
