// NeuroDetect-AI Wokwi simulation: HR, Temp, Reaction Time
// Board: Arduino Uno
// Pin 2: Button (reaction time)

unsigned long lastBeat = 0;
float phase = 0.0;
unsigned long lastButtonPress = 0;

void setup() {
	Serial.begin(115200);
	pinMode(2, INPUT_PULLUP);
}

void loop() {
	// Simulate HR as sine wave around 72 bpm +/- noise
	phase += 0.05;
	float hr = 72.0 + 5.0 * sin(phase) + random(-200, 200) / 100.0;
	if (hr < 50) hr = 50;
	if (hr > 120) hr = 120;

	// Simulate temperature with slow drift
	static float temp = 36.8;
	temp += random(-5, 6) / 100.0; // +/- 0.05
	if (temp < 35.5) temp = 35.5;
	if (temp > 37.8) temp = 37.8;

	// Reaction time based on time between button presses
	static unsigned long lastPress = millis();
	unsigned long rt = 0;
	int buttonState = digitalRead(2);
	if (buttonState == LOW) {
		unsigned long now = millis();
		rt = now - lastPress;
		lastPress = now;
		// Debounce
		delay(50);
	}

	Serial.print("{\"hr\": ");
	Serial.print((int)hr);
	Serial.print(", \"temp\": ");
	Serial.print(temp, 1);
	Serial.print(", \"rt_ms\": ");
	Serial.print((int)rt);
	Serial.println("}");

	delay(2000);
}
