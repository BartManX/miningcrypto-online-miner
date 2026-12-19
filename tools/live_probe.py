#!/usr/bin/env python3
"""Temporary live stratum probe: raw handshake dump for the five new pools."""
import json
import socket
import time

AGENT = "mhminer/2.24"
TESTS = [
    ("ksh", "de.miningcrypto.online", 9781, "blinkhash", "SecQS9bTbCTqyB6i857X77VZmJvkYmTKfo.live1"),
    ("obd", "de.miningcrypto.online", 8881, "blinkhash", "MRDZdjiiMrSTLYHaocnNoUxLakaVHm9FA6.live1"),
    ("nemb", "de.miningcrypto.online", 17520, "blinkhash", "NdENb4caVPq5nqhqssnLFrmhUGMKQToFz6.live1"),
    ("fuc", "pool.miningcrypto.online", 3073, "miningcore", "fuc1qnt4kydw9hdlkpe243fxja4tuehhfvnyalxq0wc.live1"),
    ("kpow", "pool.miningcrypto.online", 3091, "ethstratum", "0x7721Ee93E24aAAb38CE476Bf41f040EbAb074b54.live1"),
]


def probe(name, host, port, kind, login):
    print(f"=== {name} {host}:{port} login={login}", flush=True)
    try:
        s = socket.create_connection((host, port), timeout=15)
        s.settimeout(1)
    except Exception as e:
        print("CONNECT FAIL", repr(e), flush=True)
        return

    def send(o):
        s.sendall((json.dumps(o) + "\n").encode())

    if kind == "blinkhash":
        send({"id": 1, "method": "mining.subscribe", "params": [AGENT, None]})
        send({"id": 2, "method": "mining.authorize", "params": [login, "x"]})
    elif kind == "miningcore":
        send({"id": 1, "method": "mining.subscribe", "params": [AGENT]})
        send({"id": 2, "method": "mining.authorize", "params": [login, "x"]})
    else:
        send({"id": 1, "method": "mining.subscribe", "params": [AGENT, "EthereumStratum/1.0.0"]})
        send({"id": 2, "method": "mining.authorize", "params": [login, "x"]})
    end = time.time() + 8
    buf = b""
    while time.time() < end:
        try:
            d = s.recv(65536)
            if not d:
                print("EOF", flush=True)
                break
            buf += d
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    print("<<", line.decode(errors="replace")[:500], flush=True)
        except socket.timeout:
            continue
        except Exception as e:
            print("ERR", repr(e), flush=True)
            break
    s.close()


for t in TESTS:
    probe(*t)
