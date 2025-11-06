import asyncio
import json
import random
import argparse


async def vitals_generator(interval: float = 0.2):
	while True:
		msg = {
			"hr": int(random.gauss(72, 5)),
			"temp": round(random.gauss(36.8, 0.2), 1),
			"rt_ms": int(max(200, random.gauss(380, 50))),
		}
		yield json.dumps(msg)
		await asyncio.sleep(interval)


async def handler(websocket, path, interval: float):
	async for msg in vitals_generator(interval=interval):
		await websocket.send(msg)


async def main(host: str, port: int, interval: float):
	import websockets  # type: ignore
	server = await websockets.serve(lambda ws, p: handler(ws, p, interval), host, port)
	print(f"Mock vitals WS server running at ws://{host}:{port}")
	await server.wait_closed()


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--host", default="localhost")
	parser.add_argument("--port", type=int, default=8765)
	parser.add_argument("--interval", type=float, default=0.2)
	args = parser.parse_args()
	asyncio.run(main(args.host, args.port, args.interval))
