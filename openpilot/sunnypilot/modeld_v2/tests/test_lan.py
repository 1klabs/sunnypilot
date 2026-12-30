"""Native LAN startup, local history and frame ownership."""
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from openpilot.sunnypilot.modeld_v2.modeld import BIG_MODEL_TIMEOUT, prepare_native_lan


class TestLanWarmup(unittest.TestCase):
  def test_handshake_then_warmup_without_sending_a_frame(self):
    for connected in (True, False):
      model = Mock(prev_desire=np.ones(8, np.float32))
      client = model.client
      client.connect.return_value = connected
      assert prepare_native_lan(model, client) is connected
      assert model.mock_calls == [call.client.connect(BIG_MODEL_TIMEOUT), call.adapter.warmup_lan(), call.adapter.reset_warmup_buffers()]
      assert not model.prev_desire.any()

  def test_warmup_failure_closes_connection_and_resets_history(self):
    model = Mock(prev_desire=np.ones(8, np.float32))
    model.adapter.warmup_lan.side_effect = RuntimeError("warmup failed")
    with patch("openpilot.sunnypilot.modeld_v2.modeld.cloudlog"):
      assert not prepare_native_lan(model, model.client)
    model.client.close.assert_called_once()
    model.adapter.reset_warmup_buffers.assert_called_once()
    assert not model.prev_desire.any()

  def test_reset_error_never_starts_with_dummy_history(self):
    model = Mock(prev_desire=np.ones(8, np.float32))
    model.adapter.reset_warmup_buffers.side_effect = RuntimeError("reset failed")
    with self.assertRaisesRegex(RuntimeError, "reset failed"):
      prepare_native_lan(model, model.client)
