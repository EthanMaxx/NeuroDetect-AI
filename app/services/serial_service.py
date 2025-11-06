import json
import os
import random
import time
from typing import Dict, Generator, Optional, AsyncGenerator


try:
	import serial  # type: ignore
except Exception:
	serial = None  # type: ignore

try:
	import asyncio
	import websockets  # type: ignore
except Exception:
	asyncio = None  # type: ignore
	websockets = None  # type: ignore


def parse_message(line: str) -> Dict:
	"""Parse JSON message line from serial/websocket. Fallback to defaults on error."""
	try:
		obj = json.loads(line)
		return {
			"hr": int(obj.get("hr", 72)),
			"temp": float(obj.get("temp", 36.8)),
			"rt_ms": int(obj.get("rt_ms", 380)),
		}
	except Exception:
		return {"hr": 72, "temp": 36.8, "rt_ms": 380}


def validate_vitals(v: Dict) -> Dict:
	"""Clamp values to reasonable ranges and ensure keys exist."""
	hr = int(v.get("hr", 72))
	temp = float(v.get("temp", 36.8))
	rt = int(v.get("rt_ms", 380))
	hr = max(40, min(180, hr))
	temp = max(34.0, min(40.0, temp))
	rt = max(100, min(2000, rt))
	return {"hr": hr, "temp": temp, "rt_ms": rt}


def get_mock_vitals_stream(max_items: int = 60, delay_sec: float = 0.2) -> Generator[Dict, None, None]:
	"""Yield mock vitals for UI demonstration (synchronous)."""
	for _ in range(max_items):
		yield validate_vitals({
			"hr": int(random.gauss(72, 5)),
			"temp": round(random.gauss(36.8, 0.2), 1),
			"rt_ms": int(max(200, random.gauss(380, 50))),
		})
		time.sleep(delay_sec)


def iter_serial(port: str, baud: int = 115200, max_items: int = 300, delay_sec: float = 0.0) -> Generator[Dict, None, None]:
	"""Synchronous serial iterator for environments without asyncio Streamlit support."""
	if serial is None:
		yield from get_mock_vitals_stream(max_items=max_items)
		return
	try:
		with serial.Serial(port, baudrate=baud, timeout=1) as ser:
			count = 0
			while count < max_items:
				line = ser.readline().decode("utf-8", errors="ignore").strip()
				if not line:
					continue
				yield validate_vitals(parse_message(line))
				count += 1
				if delay_sec > 0:
					time.sleep(delay_sec)
	except Exception:
		yield from get_mock_vitals_stream(max_items=max_items)


async def ws_reader(url: str, max_items: int = 300) -> AsyncGenerator[Dict, None]:
	"""Async WebSocket reader that yields vitals dicts."""
	if websockets is None or asyncio is None:
		for item in get_mock_vitals_stream(max_items=max_items):
			yield item
		return
	try:
		async with websockets.connect(url) as ws:
			count = 0
			while count < max_items:
				msg = await ws.recv()
				yield validate_vitals(parse_message(msg))
				count += 1
	except Exception:
		for item in get_mock_vitals_stream(max_items=max_items):
			yield item


async def read_serial_data(port_or_ws: str, baud: int = 115200, max_items: int = 300) -> AsyncGenerator[Dict, None]:
	"""Unified async generator for serial or websocket sources.
	- If startswith ws:// or wss:// → WebSocket
	- If equals 'mock' → mock stream
	- Else → serial port string
	"""
	source = (port_or_ws or "").lower()
	if source.startswith("ws://") or source.startswith("wss://"):
		async for item in ws_reader(port_or_ws, max_items=max_items):
			yield item
		return
	if source == "mock" or serial is None:
		for item in get_mock_vitals_stream(max_items=max_items, delay_sec=0.2):
			yield item
			if asyncio is not None:
				await asyncio.sleep(0)
		return
	# Serial in async: wrap the blocking iterator
	for item in iter_serial(port_or_ws, baud=baud, max_items=max_items):
		yield item
		if asyncio is not None:
			await asyncio.sleep(0)
