"""Save what the LoRa receiver prints on USB, with the time each line arrived.

This only records. It shows enough to tell that the signal is being picked up;
all analysis happens afterwards from the saved file. Lines are written exactly as
received, so a wrong setting in config.yaml never loses data.
"""

import time
from datetime import datetime, timezone

from .ingest import parse_line


def find_port(config, port=None):
    """The port given, else the one in config.yaml, else the only USB serial port."""
    port = port or config["receiver"]["port"]
    if port:
        return port
    from serial.tools import list_ports

    found = [p.device for p in list_ports.comports() if p.vid is not None]
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError("no USB serial port found: plug in the receiver "
                                "(and check the cable carries data)")
    raise ValueError(f"several USB serial ports, choose one with --port: {', '.join(found)}")


def describe(line, fields, pressure_range):
    """Short text for the screen."""
    row = parse_line(line, fields, pressure_range)
    if row is None:
        return f"UNREADABLE (saved anyway): {line[:80]}"
    show = [("temp_c", "C"), ("pressure_hpa", "hPa"), ("rh_pct", "%RH"), ("rssi", "dBm")]
    return "  ".join(f"{row[name]:.2f} {unit}" for name, unit in show if name in row)


def save_lines(lines, path, config, echo=print, clock=lambda: datetime.now(timezone.utc)):
    """Write each received line to a new file. Returns (readable, unreadable).

    lines yields bytes, or None when nothing arrived in time.
    """
    fields = config["ingest"]["serial_fields"]
    limits = config["ingest"]["serial_pressure_hpa"]
    readable = unreadable = 0
    quiet_since = time.monotonic()
    # "x" refuses to open an existing file: raw data is never overwritten.
    with open(path, "x", encoding="utf-8") as out:
        try:
            for raw in lines:
                if raw is None:
                    if time.monotonic() - quiet_since >= config["receiver"]["silence_warn_s"]:
                        echo("nothing received: check receiver power, antenna and baud rate")
                        quiet_since = time.monotonic()
                    continue
                quiet_since = time.monotonic()
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                stamp = clock().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
                out.write(f"{stamp},{text}\n")
                out.flush()
                if parse_line(text, fields, limits) is None:
                    unreadable += 1
                else:
                    readable += 1
                echo(f"{readable:5d}  {describe(text, fields, limits)}")
        except KeyboardInterrupt:
            pass
    return readable, unreadable


def serial_lines(port, baud, echo=print):
    """Complete lines from the port, for ever. Reconnects if the cable drops."""
    import serial

    link = serial.Serial(port, baud, timeout=1)  # fails at once if the port is wrong
    buffer = b""
    while True:
        try:
            if link is None:
                link = serial.Serial(port, baud, timeout=1)
                echo("receiver reconnected")
            buffer += link.readline()
        except (serial.SerialException, OSError) as error:
            echo(f"receiver lost ({error}); trying again")
            link, buffer = None, b""
            time.sleep(1)
            yield None
            continue
        if buffer.endswith(b"\n"):
            yield buffer
            buffer = b""
        else:
            yield None


def record(run_id, config, port=None, baud=None):
    name = config["ingest"]["serial_files"][0]
    folder = config["paths"]["runs"] / run_id
    path = folder / name
    if path.exists():
        raise ValueError(f"{path} already exists: use a new run id")
    port = find_port(config, port)
    baud = baud or config["receiver"]["baud"]
    lines = serial_lines(port, baud)
    first = next(lines)  # opens the port before any folder or file is made
    folder.mkdir(parents=True, exist_ok=True)

    def everything():
        yield first
        yield from lines

    print(f"recording {port} at {baud} baud into {path}\nCtrl+C to stop")
    readable, unreadable = save_lines(everything(), path, config)
    print(f"\n{readable} readable and {unreadable} unreadable lines saved to {path}")
    if unreadable and not readable:
        print("nothing could be read: check receiver.baud and ingest.serial_fields in config.yaml")
    others = [n for n in config["ingest"]["sd_log_files"]
              + config["ingest"]["mission_control_files"] if (folder / n).exists()]
    if others:
        print(f"note: {others[0]} is also in this folder and will be used instead")
    print(f"next: python -m altair_post all --run {run_id}")
