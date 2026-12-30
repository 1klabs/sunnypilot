"""Native LAN startup, local history and frame ownership."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from openpilot.selfdrive.modeld.tests.test_gpu_on_lan_response import client, response
from openpilot.sunnypilot.modeld_v2.model_adapters import NativeTinygradAdapter
from openpilot.sunnypilot.modeld_v2.modeld import BIG_MODEL_TIMEOUT, infer_native_lan, prepare_native_lan


class TestLanWarmup(unittest.TestCase):
  def test_handshake_then_warmup_without_sending_a_frame(self):
    for connected in (True, False):
      model = Mock(prev_desire=np.ones(8, np.float32), numpy_inputs={})
      model.client.connect.return_value = connected
      assert prepare_native_lan(model, model.client) is connected
      assert model.mock_calls == [call.client.connect(BIG_MODEL_TIMEOUT), call.adapter.warmup_lan(), call.adapter.reset_warmup_buffers()]
      assert not model.prev_desire.any()

  def test_warmup_failure_closes_connection_and_resets_history(self):
    model = Mock(prev_desire=np.ones(8, np.float32), numpy_inputs={})
    model.adapter.warmup_lan.side_effect = RuntimeError("warmup failed")
    with patch("openpilot.sunnypilot.modeld_v2.modeld.cloudlog"):
      assert not prepare_native_lan(model, model.client)
    model.client.close.assert_called_once()
    model.adapter.reset_warmup_buffers.assert_called_once()
    assert not model.prev_desire.any()

  def test_reset_error_never_starts_with_dummy_history(self):
    model = Mock(prev_desire=np.ones(8, np.float32), numpy_inputs={})
    model.adapter.reset_warmup_buffers.side_effect = RuntimeError("reset failed")
    with self.assertRaisesRegex(RuntimeError, "reset failed"):
      prepare_native_lan(model, model.client)

  def test_models_requiring_external_feedback_stay_local(self):
    for key in ("prev_feat", "prev_desired_curv"):
      model = Mock(numpy_inputs={key: np.zeros(1)})
      assert not prepare_native_lan(model, model.client)
      model.client.connect.assert_not_called()
      model.adapter.warmup_lan.assert_not_called()


class TestLanOverlap(unittest.TestCase):
  def setUp(self):
    logger = patch("openpilot.sunnypilot.modeld_v2.modeld.cloudlog")
    logger.start()
    self.addCleanup(logger.stop)
    self.order = []
    self.values = np.array([[17., 18., 19., 20.]], np.float32)
    self.local = NativeTinygradAdapter.__new__(NativeTinygradAdapter)
    self.local.__dict__.update(state_pairs={"state": "next_state"}, input_queues={"state": np.zeros(1)},
                               outputs={"next_state": np.zeros(1), "outputs": SimpleNamespace(numpy=self.read, shape=self.values.shape)},
                               host=None, frame_inputs={}, run_model=self.submit,
                               warp=lambda: SimpleNamespace(numpy=lambda: np.zeros((2, 6, 128, 256), np.uint8)))
    self.model = Mock(adapter=self.local, numpy_inputs={"desire": np.zeros(8)}, desire_key="desire",
                      vision_output_slices={"action": slice(2, 4)})

  def submit(self, host, state, output_buffers):
    self.order.append("submit")
    output_buffers["next_state"][:] = state + 1

  def read(self):
    self.order.append("read")
    return self.values

  def infer(self, c):
    return infer_native_lan(self.model, c, np.array([1., 0.]), np.array([.3, .8]), clear_turn=True)

  def test_receive_after_submit_and_before_gpu_readback(self):
    c, conn = client(response())
    conn.request.side_effect = lambda *a, **kw: self.order.append("send")
    conn.getresponse.side_effect = lambda: self.order.append("receive") or response()
    result, layout = self.infer(c)
    assert self.order == ["send", "submit", "receive", "read"]
    assert layout is c.output_slices and result[layout["action"]].tolist() == [1., 2.]
    assert self.local.input_queues["state"][0] == 1 and c.connected

  def test_bad_reply_uses_this_frame_once_and_closes(self):
    for bad in (response("0"), response("1", fault=True), response("1", history=0), TimeoutError()):
      c, conn = client(response(), bad)
      before = self.local.input_queues["state"][0]
      self.infer(c)
      self.values[0, 2] += 1
      result, layout = self.infer(c)
      assert self.local.input_queues["state"][0] == before + 2
      assert layout is self.model.vision_output_slices
      assert np.array_equal(result, self.values[0])
      assert not np.shares_memory(result, self.values)
      assert not c.connected
      conn.close.assert_called_once()

  def test_failed_send_still_runs_local_once(self):
    c, conn = client(response())
    conn.request.side_effect = ConnectionResetError()
    result, layout = self.infer(c)
    assert self.order == ["submit", "read"] and not c.connected
    assert result[layout["action"]].tolist() == [19., 20.]

  def test_warp_error_does_not_send_or_reuse_a_reply(self):
    c, conn = client(response())
    conn.reset_mock()
    self.local.warp = Mock(side_effect=RuntimeError("warp error"))
    result, layout = self.infer(c)
    conn.request.assert_not_called()
    conn.getresponse.assert_not_called()
    assert self.order == ["submit", "read"] and not c.connected
    assert layout is self.model.vision_output_slices and np.array_equal(result, self.values[0])

  def test_readback_failure_after_disconnect_reverts_the_queue(self):
    c, conn = client(ConnectionResetError())
    prev = self.local.input_queues["state"]
    self.local.outputs["outputs"].numpy = Mock(side_effect=RuntimeError("readback error"))
    with self.assertRaisesRegex(RuntimeError, "readback error"):
      self.infer(c)
    assert self.local.input_queues["state"] is prev
    assert not c.connected
    conn.close.assert_called_once()

  def test_invalid_local_cannot_be_masked_by_a_valid_reply(self):
    c, _ = client(response())
    prev = self.local.input_queues["state"]
    self.values[0, 0] = np.nan
    with self.assertRaisesRegex(RuntimeError, "invalid local LAN prediction"):
      self.infer(c)
    assert self.local.input_queues["state"] is prev
    assert self.order == ["submit", "read"]
