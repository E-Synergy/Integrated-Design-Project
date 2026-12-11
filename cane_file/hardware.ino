// =====================================================================
// HARDWARE INITIALIZATION & PHYSICAL INPUTS
// =====================================================================

void initHardware() {
    Serial.begin(BAUD_RATE);
    // Note: Keep `while (!Serial)` commented out if running untethered on battery
    // while (!Serial) delay(10);

    pinMode(RESET_BUTTON_PIN, INPUT_PULLUP);
    pinMode(ALARM_PIN, OUTPUT);
    digitalWrite(ALARM_PIN, HIGH);

    Wire.begin(I2C_SDA, I2C_SCL);
    if (!mpu.begin()) {
        LOG_PRINTLN("Failed to find MPU6050 chip! Halting.");
        while (1) delay(10);
    }

    mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

    LOG_PRINTLN("MPU6050 Initialized at 50Hz.");
    LOG_PRINTLN("Filling circular buffer (some samples required)...");
}