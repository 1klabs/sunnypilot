#!/usr/bin/env python3
"""
USB network: a wired link to a laptop through a USB Ethernet adapter on the device (RTL8153,
AX88179, or any CDC-Ether/NCM one; AGNOS has the drivers built in) and an Ethernet cable.

The device takes the address from UsbNetworkAddress (default 10.47.0.1/24, CIDR form) through a
NetworkManager connection, configured over D-Bus so polkit authorizes it, the same path the
settings UI uses for tethering. The connection isn't tied to an interface name, so an adapter
plugged in at any time gets it; the device has no other wired Ethernet. An adapter the kernel names
usb* (cdc_ncm, e.g. the RTL8157 that r8152 doesn't know) is unmanaged by AGNOS's NetworkManager
config (interface-name:usb*, for the modem's usb0), which D-Bus can't override, so we address it
ourselves, and hardwared does it again when one is plugged in later.

The laptop gets its address over DHCP from our own dnsmasq. By default it hands out no router
and no DNS server, so the laptop keeps its own internet connection. With UsbNetworkGateway the
device becomes the laptop's router and DNS (dnsmasq forwards to the device's resolvers) and NATs
its traffic out of whichever uplink the device uses (Wi-Fi, or LTE on ppp0/rmnet, whose address
changes and whose MTU is below the cable's 1500, so forwarded TCP gets its MSS clamped).

Turned on from Settings -> lan gpu -> usb network (UsbNetworkEnabled), re-applied at boot by
hardwared.

  python -m openpilot.system.hardware.usb_network [up|down]
"""
import glob
import ipaddress
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

from openpilot.common.hardware.usb import PRIMARY_USB_CONTROLLER, controller
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

CONNECTION_ID = "USB network"
DEFAULT_ADDRESS = "10.47.0.1/24"
DNSMASQ_PID = "/run/usb-network-dnsmasq.pid"
DNSMASQ_LEASES = "/run/usb-network-dnsmasq.leases"
RULE_TAG = "usb-network"  # iptables comment on every rule we add, so teardown removes exactly ours
NET_PATH = Path("/sys/class/net")


def adapters() -> list[str]:
  """Interfaces of USB Ethernet adapters on the USB-C port (not the modem, which is on the other controller)."""
  try:
    return sorted(net.name for net in NET_PATH.iterdir()
                  if (net / "device").exists() and (ctrl := controller(net / "device")) is not None and ctrl.name == PRIMARY_USB_CONTROLLER)
  except OSError:
    return []


def adapter_present() -> bool:
  """A USB Ethernet adapter on the USB-C port. The port is the chestnut's, so its cable isn't one then."""
  return len(adapters()) > 0


def candidates() -> list[str]:
  """Wired interfaces one can pick as the inference interface: Ethernet with a device, not Wi-Fi."""
  try:
    return sorted(net.name for net in NET_PATH.iterdir()
                  if (net / "device").exists() and not (net / "wireless").exists() and not (net / "phy80211").exists()
                  and (net / "type").read_text().strip() == "1")  # ARPHRD_ETHER
  except OSError:
    return []


def selected_interface() -> str | None:
  """The inference interface picked in settings (UsbNetworkInterface); None is auto."""
  return Params().get("UsbNetworkInterface") or None


def interface_label(picked: str | None) -> str:
  """For settings: the picked interface, or what auto finds now."""
  return picked or f"auto ({', '.join(adapters()) or 'no adapter'})"


def interfaces() -> list[str]:
  """Where the USB network runs: the picked inference interface, else the adapters on the USB-C port."""
  if (picked := selected_interface()) is None:
    return adapters()
  return [picked] if (NET_PATH / picked).exists() else []


def parse_address(text: str) -> ipaddress.IPv4Interface | None:
  """Device address on the USB link in CIDR form, e.g. 10.47.0.1/24. Private IPv4, /8 to /30."""
  try:
    iface = ipaddress.IPv4Interface(text.strip())
  except ValueError:
    return None
  if not iface.ip.is_private or not 8 <= iface.network.prefixlen <= 30:
    return None
  if iface.ip in (iface.network.network_address, iface.network.broadcast_address):
    return None
  return iface


def configured_address() -> ipaddress.IPv4Interface:
  return parse_address(Params().get("UsbNetworkAddress") or "") or ipaddress.IPv4Interface(DEFAULT_ADDRESS)


def dnsmasq_args(address: ipaddress.IPv4Interface, gateway: bool = False) -> list[str]:
  """DHCP on the USB Ethernet adapter. Without gateway: no DNS server, and no router or DNS handed out.
  With gateway: dnsmasq hands itself out as router and DNS, forwarding to the device's resolvers."""
  net = address.network
  if address.ip + 1 < net.broadcast_address:
    first, last = address.ip + 1, net.broadcast_address - 1
  else:
    first, last = net.network_address + 1, address.ip - 1
  args = ["dnsmasq", "--conf-file=/dev/null", "--bind-dynamic",
          f"--listen-address={address.ip}",  # only the adapter has it, whatever the kernel names it (eth*, enx*, usb*)
          f"--dhcp-range={first},{last},{net.netmask},12h",
          f"--dhcp-leasefile={DNSMASQ_LEASES}", f"--pid-file={DNSMASQ_PID}"]
  if gateway:
    return args
  return args + ["--port=0", "--dhcp-option=3", "--dhcp-option=6"]  # no data: send no router and no DNS server


def nat_rules(address: ipaddress.IPv4Interface) -> list[tuple[str, list[str]]]:
  """(table, rule) for sharing the device's internet with the laptop, each tagged with RULE_TAG."""
  net = str(address.network)
  tag = ["-m", "comment", "--comment", RULE_TAG]
  return [
    # out of any uplink (wlan0, ppp0, rmnet...); MASQUERADE follows LTE's changing address
    ("nat", ["POSTROUTING", "-s", net, "!", "-d", net, *tag, "-j", "MASQUERADE"]),
    ("filter", ["FORWARD", "-s", net, *tag, "-j", "ACCEPT"]),
    ("filter", ["FORWARD", "-d", net, "-m", "conntrack", "--ctstate", "RELATED,ESTABLISHED", *tag, "-j", "ACCEPT"]),
    # the uplink's MTU (ppp0/LTE) is below the cable's 1500: clamp forwarded TCP so connections don't stall
    ("mangle", ["FORWARD", "-p", "tcp", "--tcp-flags", "SYN,RST", "SYN", "-s", net, *tag, "-j", "TCPMSS", "--clamp-mss-to-pmtu"]),
    ("mangle", ["FORWARD", "-p", "tcp", "--tcp-flags", "SYN,RST", "SYN", "-d", net, *tag, "-j", "TCPMSS", "--clamp-mss-to-pmtu"]),
  ]


def _remove_nat() -> None:
  for table in ("nat", "filter", "mangle"):
    rules = subprocess.run(["sudo", "iptables", "-t", table, "-S"], capture_output=True, text=True).stdout
    for line in rules.splitlines():
      if line.startswith("-A ") and f"--comment {RULE_TAG}" in line:
        subprocess.run(["sudo", "iptables", "-t", table, "-D", *shlex.split(line)[1:]], capture_output=True)


def _add_nat(address: ipaddress.IPv4Interface) -> None:
  subprocess.run(["sudo", "sysctl", "-q", "-w", "net.ipv4.ip_forward=1"], check=True, capture_output=True)
  for table, rule in nat_rules(address):
    # inserted first in the chain, ahead of any DROP rule
    subprocess.run(["sudo", "iptables", "-t", table, "-I", *rule], check=True, capture_output=True)


def _stop_dnsmasq() -> None:
  subprocess.run(["sudo", "pkill", "-F", DNSMASQ_PID], capture_output=True)
  subprocess.run(["sudo", "rm", "-f", DNSMASQ_LEASES], capture_output=True)  # so peer_address doesn't find a stale laptop


# NetworkManager over D-Bus (polkit-authorized, like the hotspot)

def _nm_connection(conn, address: ipaddress.IPv4Interface | None, iface: str | None = None) -> str | None:
  """Finds our connection; with an address, (re)creates it so it matches."""
  from jeepney import DBusAddress, new_method_call
  from openpilot.system.ui.lib.networkmanager import NM, NM_SETTINGS_PATH, NM_SETTINGS_IFACE, NM_CONNECTION_IFACE

  settings = DBusAddress(NM_SETTINGS_PATH, bus_name=NM, interface=NM_SETTINGS_IFACE)
  method = 'manual'  # DHCP and NAT are ours (dnsmasq_args, nat_rules), not NetworkManager's shared mode
  for path in conn.send_and_get_reply(new_method_call(settings, 'ListConnections')).body[0]:
    addr = DBusAddress(path, bus_name=NM, interface=NM_CONNECTION_IFACE)
    current = conn.send_and_get_reply(new_method_call(addr, 'GetSettings')).body[0]
    if current['connection']['id'][1] != CONNECTION_ID:
      continue
    if address is None:
      return path
    ipv4 = current.get('ipv4', {})
    data = ipv4.get('address-data', ('', []))[1]
    if current['connection'].get('interface-name', ('s', None))[1] == iface and data and ipv4.get('method', ('', ''))[1] == method and \
       data[0]['address'][1] == str(address.ip) and data[0]['prefix'][1] == address.network.prefixlen:
      return path
    conn.send_and_get_reply(new_method_call(addr, 'Delete'))  # subnet or interface changed in settings, or an old shared/gadget one
  if address is None:
    return None
  connection = {
    'connection': {
      'type': ('s', '802-3-ethernet'),
      'uuid': ('s', str(uuid.uuid4())),
      'id': ('s', CONNECTION_ID),
      'autoconnect': ('b', True),
      **({'interface-name': ('s', iface)} if iface else {}),
    },
    'ipv4': {
      'method': ('s', method),
      'address-data': ('aa{sv}', [[('address', ('s', str(address.ip))), ('prefix', ('u', address.network.prefixlen))]]),
      'never-default': ('b', True),
    },
    'ipv6': {'method': ('s', 'ignore')},
  }
  return conn.send_and_get_reply(new_method_call(settings, 'AddConnection', 'a{sa{sv}}', (connection,))).body[0]


def _nm_managed(conn, iface: str) -> bool:
  from jeepney import DBusAddress, new_method_call
  from jeepney.wrappers import DBusErrorResponse, Properties, unwrap_msg
  from openpilot.system.ui.lib.networkmanager import NM, NM_PATH, NM_IFACE, NM_DEVICE_IFACE
  try:
    path = unwrap_msg(conn.send_and_get_reply(new_method_call(DBusAddress(NM_PATH, bus_name=NM, interface=NM_IFACE), 'GetDeviceByIpIface', 's', (iface,))))[0]
  except DBusErrorResponse:
    return False  # NetworkManager doesn't know it (yet)
  return bool(unwrap_msg(conn.send_and_get_reply(Properties(DBusAddress(path, bus_name=NM, interface=NM_DEVICE_IFACE)).get('Managed')))[0][1])


def _address_unmanaged(conn, address: ipaddress.IPv4Interface, on: bool = True) -> None:
  """Interfaces NetworkManager won't take get the address from us. It comes off every other one
  (an interface picked before), and off all of them when not on."""
  targets = interfaces() if on else []
  for iface in candidates():
    if _nm_managed(conn, iface):
      continue
    if iface in targets:
      subprocess.run(["sudo", "ip", "-4", "addr", "flush", "dev", iface], capture_output=True)
      subprocess.run(["sudo", "ip", "addr", "add", str(address), "dev", iface], check=True, capture_output=True)
      subprocess.run(["sudo", "ip", "link", "set", iface, "up"], check=True, capture_output=True)
    else:
      subprocess.run(["sudo", "ip", "addr", "del", str(address), "dev", iface], capture_output=True)  # usually not there


def address_adapters() -> None:
  """An adapter plugged in after up() (hardwared)."""
  from jeepney.io.blocking import open_dbus_connection
  try:
    with open_dbus_connection(bus="SYSTEM") as conn:
      _address_unmanaged(conn, configured_address())
  except Exception:
    cloudlog.exception("usb network: addressing an adapter failed")


def keep_up(end_event) -> None:
  """hardwared: up() at boot when turned on, then addresses each adapter plugged in later."""
  params = Params()
  if params.get_bool("UsbNetworkEnabled"):
    up()  # our DHCP server doesn't outlive a reboot
  seen = _adapter_ids()
  while not end_event.wait(2.):
    if (current := _adapter_ids()) != seen and current and params.get_bool("UsbNetworkEnabled"):
      address_adapters()
    seen = current


def _adapter_ids() -> set[tuple[str, str]]:
  """(name, ifindex): a replugged adapter gets a new ifindex, often under the same name."""
  ids = set()
  for iface in interfaces():
    try:
      ids.add((iface, (NET_PATH / iface / "ifindex").read_text().strip()))
    except OSError:
      pass
  return ids


def up() -> bool:
  """Idempotent. NetworkManager brings the link up whenever an adapter is plugged in."""
  from jeepney.io.blocking import open_dbus_connection
  address, gateway = configured_address(), Params().get_bool("UsbNetworkGateway")
  try:
    _stop_dnsmasq()
    _remove_nat()
    with open_dbus_connection(bus="SYSTEM") as conn:
      if _nm_connection(conn, address, selected_interface()) is None:
        return False
      _address_unmanaged(conn, address)
    subprocess.run(["sudo", *dnsmasq_args(address, gateway)], check=True, capture_output=True)  # forks into the background
    if gateway:
      _add_nat(address)
    return True
  except Exception:
    cloudlog.exception("usb network: bring-up failed")
    return False


def down() -> None:
  from jeepney import DBusAddress, new_method_call
  from jeepney.io.blocking import open_dbus_connection
  from openpilot.system.ui.lib.networkmanager import NM, NM_CONNECTION_IFACE
  try:
    _stop_dnsmasq()
    _remove_nat()
    with open_dbus_connection(bus="SYSTEM") as conn:
      if (path := _nm_connection(conn, None)) is not None:
        conn.send_and_get_reply(new_method_call(DBusAddress(path, bus_name=NM, interface=NM_CONNECTION_IFACE), 'Delete'))
      _address_unmanaged(conn, configured_address(), on=False)
  except Exception:
    cloudlog.exception("usb network: teardown failed")


def peer_address() -> str | None:
  """The laptop on the other end: newest DHCP lease on our subnet, else a live neighbor on it."""
  address = configured_address()

  def on_link(ip: str) -> bool:
    try:
      return ipaddress.IPv4Address(ip) in address.network and ipaddress.IPv4Address(ip) != address.ip
    except ValueError:
      return False

  rows = []
  for leases in [DNSMASQ_LEASES] + glob.glob("/var/lib/NetworkManager/dnsmasq-*.leases") + ["/var/lib/misc/dnsmasq.leases"]:
    try:
      with open(leases) as f:
        rows += [r for r in (line.split() for line in f) if len(r) >= 3 and on_link(r[2])]  # expiry mac ip ...
    except OSError:
      pass
  if rows:
    return max(rows, key=lambda r: int(r[0]))[2]

  neigh = subprocess.run(["ip", "-4", "neigh", "show"], capture_output=True, text=True).stdout
  for parts in (line.split() for line in neigh.splitlines()):
    if parts and parts[-1] in ("REACHABLE", "STALE", "DELAY", "PROBE") and on_link(parts[0]):
      return parts[0]
  return None


if __name__ == "__main__":
  if sys.argv[1:] == ["down"]:
    down()
    print("usb network down")
  else:
    print(f"connection {'set' if up() else 'failed'}, device {configured_address()}, peer {peer_address()}")
