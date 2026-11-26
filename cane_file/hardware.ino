// =====================================================================
// HARDWARE INITIALIZATION & PHYSICAL INPUTS
// =====================================================================

void initHardware() {
    Serial.begin(BAUD_RATE);
    // Note: Keep `while (!Serial)` commented out if running untethered on battery
    // while (!Serial) delay(10);

    pinMode(RESET_BUTTON_PIN, INPUT_PULLUP);

    Wire.begin(I2C_SDA, I2C_SCL);
    if (!mpu.begin()) {
        LOG_PRINTLN("Failed to find MPU6050 chip! Halting.");
        while (1) delay(10);
    }

    mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

    LOG_PRINTLN("MPU6050 Initialized at 50Hz.");
    LOG_PRINTLN("Filling circular buffer (100 samples required)...");
}

bool readPhysicalResetButton() {
    bool reading = digitalRead(RESET_BUTTON_PIN);
    unsigned long now = millis();

    if (reading != lastButtonReading) {
        lastButtonChangeTime = now;
        lastButtonReading = reading;
    }

    if (now - lastButtonChangeTime >= BUTTON_DEBOUNCE_MS) {
        if (reading != stableButtonState) {
            stableButtonState = reading;

            // INPUT_PULLUP: LOW means pressed.
            if (stableButtonState == LOW) {
                return true;
            }
        }
    }

    return false;
}