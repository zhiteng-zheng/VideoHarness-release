"""A shared FIFO for bounded GPU and CPU ASR execution slots."""
from __future__ import annotations

import json
import os
import queue
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

HYBRID_WORKER_POLICY = 'existing-funasr-hybrid-gpu-cpu-v1'
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'ui/.runtime/asr_dispatch.json'


def dispatch_configuration(original_url: str):
    if os.environ.get('AUTO_VIDEO_CPU_ASR_SPILLOVER') != '1':
        return None
    path = Path(os.environ.get('AUTO_VIDEO_ASR_DISPATCH_CONFIG', str(DEFAULT_CONFIG)))
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    if not config.get('enabled') or config.get('gpu_worker_url') != original_url.rstrip('/'):
        return None
    endpoint = urlparse(config['worker_url'])
    if (endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
            or endpoint.path or not 1 <= int(config['cpu_workers']) <= 16
            or not 1 <= int(config['gpu_workers']) <= 64):
        raise ValueError('Invalid registered local ASR dispatcher')
    return config


class LocalASRDispatcher:
    def __init__(self, *, gpu_workers: int, cpu_workers: int,
                 execute: Callable, gpu_capacity: Callable):
        self.limits = {'cuda': gpu_workers, 'cpu': cpu_workers}
        if gpu_workers < 1 or cpu_workers < 1:
            raise ValueError('Both ASR pools require positive concurrency')
        self.execute = execute
        self.gpu_capacity = gpu_capacity
        self.pending = queue.Queue()
        self.condition = threading.Condition()
        self.active = {'cuda': 0, 'cpu': 0}
        self.peak = {'cuda': 0, 'cpu': 0}
        self.completed = {'cuda': 0, 'cpu': 0}
        self.failed = {'cuda': 0, 'cpu': 0}
        self.stopped = False
        self.threads = []
        for device, count in self.limits.items():
            for index in range(count):
                thread = threading.Thread(target=self._consume, args=(device,), daemon=True,
                                          name=f'hybrid-asr-{device}-{index}')
                thread.start()
                self.threads.append(thread)

    def submit(self, payload):
        future = Future()
        with self.condition:
            if self.stopped:
                raise RuntimeError('ASR dispatcher has stopped')
            self.pending.put((future, payload))
            self.condition.notify_all()
        return future

    def _consume(self, device):
        while True:
            with self.condition:
                while True:
                    if self.stopped:
                        return
                    capacity = self.gpu_capacity(self.active['cuda']) if device == 'cuda' else self.limits['cpu']
                    if not self.pending.empty() and self.active[device] < capacity:
                        future, payload = self.pending.get_nowait()
                        if not future.set_running_or_notify_cancel():
                            continue
                        self.active[device] += 1
                        self.peak[device] = max(self.peak[device], self.active[device])
                        break
                    self.condition.wait(timeout=.5)
            succeeded = False
            try:
                result = self.execute(device, payload)
                succeeded = True
                future.set_result(result)
            except Exception as error:
                future.set_exception(error)
            finally:
                with self.condition:
                    self.active[device] -= 1
                    (self.completed if succeeded else self.failed)[device] += 1
                    self.condition.notify_all()

    def health(self):
        with self.condition:
            return {'workers': sum(self.limits.values()), 'limits': dict(self.limits),
                    'active': dict(self.active), 'peak_active': dict(self.peak),
                    'completed': dict(self.completed), 'failed': dict(self.failed),
                    'queued': self.pending.qsize()}

    def close(self):
        with self.condition:
            self.stopped = True
            while not self.pending.empty():
                future, _ = self.pending.get_nowait()
                future.cancel()
            self.condition.notify_all()
        for thread in self.threads:
            thread.join(timeout=2)
