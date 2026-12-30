"""LAN replies must belong to the frame that asked for them."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.selfdrive.modeld import gpu_on_lan as lan


def response(frame="0", outputs=None, *, header=None, extra=b"", history=1, fault=False):
  values = np.array([1., 2., 3.], np.float32) if outputs is None else outputs
  out = {"name": "outputs", "shape": [1, values.size], "datatype": "FP32", "parameters": {"binary_data_size": values.nbytes}}
  msg = {"id": frame, "parameters": {"history_frames": history, "non_finite": fault}, "outputs": [out]}
  if header is not None:
    header(msg)
  head = json.dumps(msg).encode()
  return Mock(status=200, read=Mock(return_value=head + values.tobytes() + extra), getheader=Mock(return_value=str(len(head))))


def client(*replies, support=True):
  c = lan.GpuOnLan("127.0.0.1")
  parameters: dict[str, str | bool] = {"output_slices": json.dumps({"action": [0, 2]})}
  if support:
    parameters["clear_turn_desire"] = True
  info = {"parameters": parameters, "outputs": [{"name": "outputs", "shape": [1, 3], "datatype": "FP32"}]}
  meta = Mock(status=200, read=Mock(return_value=json.dumps(info).encode()))
  conn = Mock()
  conn.getresponse.side_effect = [Mock(status=200), meta, *replies]
  with patch.object(lan.http.client, "HTTPConnection", return_value=conn), patch.object(lan, "cloudlog"):
    assert c.connect(0.)
  return c, conn


def frame(c, clear=False):
  return c.infer(np.zeros(3, np.uint8), np.zeros(8), np.zeros(2), np.zeros(2), clear_turn_desire=clear)


class TestResponse(unittest.TestCase):
  def test_reject_wrong_or_missing_id(self):
    for msg in (response("1"), response(header=lambda m: m.pop("id"))):
      with self.assertRaises(ConnectionError):
        frame(client(msg)[0])

  def test_reject_fault_or_bad_layout(self):
    for msg in (response(fault=True), response(extra=b"trailing"), response(outputs=np.zeros(2, np.float32)),
                response(header=lambda m: m["outputs"].append(m["outputs"][0])),
                response(header=lambda m: m["outputs"][0].update(shape=[1, 2])),
                response(header=lambda m: m["outputs"][0].update(datatype="INT32")),
                response(header=lambda m: m["outputs"][0]["parameters"].update(binary_data_size=11))):
      with self.assertRaises(ValueError):
        frame(client(msg)[0])

  def test_reject_invalid_values_and_history(self):
    with self.assertRaises(RuntimeError):
      frame(client(response(outputs=np.array([0., np.nan, 3.], np.float32)))[0])
    for history in (0, True, -1):
      c, _ = client(response(), response("1", history=history))
      frame(c)
      with self.assertRaises(RuntimeError):
        frame(c)

  def test_existing_server_and_turn_extension(self):
    for capable in (True, False):
      c, conn = client(response(), response("1", history=2), response("2", history=3), support=capable)
      for i in range(3):
        a = frame(c, i == 1)
        assert a.tolist() == [1., 2., 3.]
        a[0] = -1.  # modeld parses in place
        assert a[0] == -1.
        args = conn.request.call_args
        n = int(args.kwargs["headers"]["Inference-Header-Content-Length"])
        body = args.kwargs["body"]
        meta = json.loads(body[:n])
        assert meta["id"] == str(i) and meta["parameters"]["sequence_start"] == (i == 0)
        assert meta["parameters"].get("clear_turn_desire") == (True if capable and i == 1 else None)
        assert len(body) - n == 51

  def test_close_on_failed_handshake(self):
    conn = Mock()
    conn.getresponse.side_effect = [Mock(status=200), Mock(status=503)]
    with patch.object(lan.http.client, "HTTPConnection", return_value=conn), patch.object(lan, "cloudlog"), patch.object(lan.time, "sleep"):
      c = lan.GpuOnLan("127.0.0.1")
      assert not c.connect(0.)
      conn.close.assert_called_once()
