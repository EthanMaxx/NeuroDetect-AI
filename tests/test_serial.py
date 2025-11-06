from app.services.serial_service import parse_message, get_mock_vitals_stream


def test_parse_message_valid():
	msg = '{"hr": 70, "temp": 36.6, "rt_ms": 400}'
	v = parse_message(msg)
	assert v["hr"] == 70 and abs(v["temp"] - 36.6) < 1e-5 and v["rt_ms"] == 400


def test_parse_message_invalid_returns_defaults():
	msg = 'not json'
	v = parse_message(msg)
	assert "hr" in v and "temp" in v and "rt_ms" in v


def test_mock_stream_length():
	count = 0
	for _ in get_mock_vitals_stream(max_items=15, delay_sec=0.0):
		count += 1
	assert count == 15


def test_mock_stream_value_ranges():
	for v in get_mock_vitals_stream(max_items=10, delay_sec=0.0):
		hr = v["hr"]
		temp = v["temp"]
		rt = v["rt_ms"]
		assert 40 <= hr <= 180
		assert 34.0 <= temp <= 40.0
		assert 100 <= rt <= 2000
