# SPDX-License-Identifier: Apache-2.0
"""Frame-size fast-fail for the UCX NPU send path."""

from __future__ import annotations

import queue
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_ascend.distributed.lwd_data_plane.host import ucx_io
from vllm_ascend.distributed.lwd_data_plane.host.ucx_io import LwdNpuUcxChannelIo


class _Stream:
    def __init__(self, events: list) -> None:
        self.events = events

    def wait_stream(self, producer: object) -> None:
        self.events.append(("wait", producer))


class _RecordingQueue(queue.Queue):
    def __init__(self, events: list) -> None:
        super().__init__()
        self.events = events

    def put(self, item, *args, **kwargs) -> None:
        self.events.append(("put", item[0]))
        super().put(item, *args, **kwargs)


@pytest.fixture(autouse=True)
def producer_stream(monkeypatch):
    producer = object()
    npu = SimpleNamespace(current_stream=lambda: producer)
    monkeypatch.setattr(ucx_io.torch, "npu", npu, raising=False)
    return producer


class _Tensor:
    def __init__(self, numel: int, element_size: int = 2) -> None:
        self._numel = numel
        self._element_size = element_size

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


class _Future:
    pass


def _send_io(block_bytes: int, env: str):
    io = object.__new__(LwdNpuUcxChannelIo)
    io.tag = "lwd_up/send"
    io._tr_submit_send = False
    io._block_bytes = block_bytes
    io._block_env = env
    io._events = []
    io._stream = _Stream(io._events)
    io._sq = _RecordingQueue(io._events)
    return io


def test_send_frame_over_block_raises_before_queueing() -> None:
    io = _send_io(128 << 20, "data_plane_host.up_buffer_size")
    # 20,480 tokens x 4,168 bf16 elements/token = 162.8 MiB.
    tensor = _Tensor(20_480 * 4_168)

    with pytest.raises(RuntimeError, match="data_plane_host.up_buffer_size"):
        io.submit_send(2, tensor, None, None, _Future())

    assert io._sq.empty()


def test_send_frame_within_block_is_queued() -> None:
    io = _send_io(128 << 20, "data_plane_host.up_buffer_size")
    tensor = _Tensor(8_000 * 4_168)

    io.submit_send(2, tensor, None, None, _Future())

    assert io._sq.qsize() == 1
    queued = io._sq.queue[0]
    assert queued[0] == 2
    assert isinstance(queued[4], float)


def test_send_waits_for_the_producer_before_queueing(producer_stream) -> None:
    """Regression: D2H must not race an asynchronous snapshot clone."""
    io = _send_io(128 << 20, "data_plane_host.up_buffer_size")
    tensor = _Tensor(8_000 * 4_168)

    io.submit_send(7, tensor, None, None, _Future())

    assert io._events == [("wait", producer_stream), ("put", 7)]


def test_early_frame_capacity_is_passed_to_the_transport(monkeypatch) -> None:
    """The old branch's 4096 early-frame budget must not fall back to 4."""
    captured = {}

    class Config:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(ucx_io, "LwdUcxConfig", Config)
    monkeypatch.setattr(ucx_io, "open_transport", lambda *args, **kwargs: object())
    monkeypatch.setattr(ucx_io.torch.npu, "Stream", lambda: object(), raising=False)
    config = ucx_io.LwdNpuUcxChannelIoConfig(
        op="recv",
        up_block_mb=128,
        down_block_mb=32,
        token=1,
    )

    ucx_io.LwdNpuUcxChannelIo(ucx_io.LwdChannelType.UP, object(), config)

    assert captured["early_max"] == 4096


def test_send_thread_never_polls_a_full_pool() -> None:
    """The send thread parks on the staging waiter; it must not call the
    blocking acquire_staging (whose 0.05s poll loop stalled the worker's
    submit path under a full pool)."""
    source = Path(ucx_io.__file__).read_text(encoding="utf-8")
    send_segment = source[source.index("def _sender_loop") : source.index("def _send_done")]
    assert "try_acquire_staging()" in send_segment
    assert "acquire_staging()" not in send_segment.replace("try_acquire_staging()", "")
    assert "register_staging_waiter()" in send_segment
