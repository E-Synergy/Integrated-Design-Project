#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

#define SDA 1
#define SCL 2
#define FSR_PIN 6

const long BAUD_RATE = 115200;
Adafruit_MPU6050 mpu;

// FSR402 Circuit & ADC Constants (3.3V supply, 10k pull-down, 12-bit ESP32 ADC)
const float VCC = 3.3;
const float R_PULLDOWN = 10000.0; // 10k ohm resistor
const float ADC_MAX = 4095.0;     // Change to 1023.0 if using a 10-bit board

// Timing parameters for a stable 50Hz (20ms) polling window
unsigned long lastTime = 0;
const unsigned long sampleInterval = 20;
const float GRAVITY_MS2 = SENSORS_GRAVITY_STANDARD; // ~9.80665 m/s^2

// Global C arrays to track physical dimensions [0]=X, [1]=Y, [2]=Z
float prevAcc[3] = {0.0, 0.0, 0.0};
float currentAcc[3];
float axialJerk[3];  

// Global variable to hold latest FSR reading
int fsrRaw = 0;
float fsrVoltage = 0.0;

// Convert m/s^2 array elements to milli-G (mg) values
void convertToMg(const float raw_ms2[3], float out_mg[3]) {
  for (int i = 0; i < 3; i++) {
    out_mg[i] = (raw_ms2[i] / GRAVITY_MS2) * 1000.0;
  }
}

// Calculate directional jerk vectors and return the resultant 3D magnitude
float calculateJerk(const float current_mg[3], const float prev_mg[3], float dt, float out_jerk[3]) {
  float sumSq = 0.0;
  for (int i = 0; i < 3; i++) {
    out_jerk[i] = (current_mg[i] - prev_mg[i]) / dt;
    sumSq += out_jerk[i] * out_jerk[i];
  }
  return sqrt(sumSq);
}

// Calculate the 3D vector resultant magnitude of acceleration
float calculateAcc(const float acc_mg[3]) {
  float sumSq = 0.0;
  for (int i = 0; i < 3; i++) {
    sumSq += acc_mg[i] * acc_mg[i];
  }
  return sqrt(sumSq);
}

// Shift array parameters forward in memory to update history
void shift_memory(float dest_array[3], const float src_array[3]) {
  for (int i = 0; i < 3; i++) {
    dest_array[i] = src_array[i];
  }
}

void mpu_settings() {
  auto AccelRange = MPU6050_RANGE_2_G;
  auto GyroRange = MPU6050_RANGE_500_DEG;
  auto Bandwidth = MPU6050_BAND_21_HZ; // Removes vibration noise

  mpu.setAccelerometerRange(AccelRange);
  mpu.setGyroRange(GyroRange);
  mpu.setFilterBandwidth(Bandwidth);

  Serial.printf("Accelerometer Range: %d\n", AccelRange);
  Serial.printf("Gyroscope Range: %d\n", GyroRange);
  Serial.printf("Bandwidth: %d\n", Bandwidth);
}

// Initialize FSR402 analog input pin
void fsr_init() {
  pinMode(FSR_PIN, INPUT);
  analogReadResolution(12); // Ensures 0-4095 resolution on ESP32
  Serial.printf("FSR402 Initialised on GPIO %d.\n", FSR_PIN);
}

// Read FSR402 raw ADC value and convert to voltage
void read_fsr() {
  fsrRaw = analogRead(FSR_PIN);
  fsrVoltage = (fsrRaw / ADC_MAX) * VCC;
}

void sensor_loop() {
  // Non-blocking execution loop locked to exactly 20ms windows (50Hz)
  if (millis() - lastTime >= sampleInterval) {
    float dt = (float)(millis() - lastTime) / 1000.0; // Dynamic dt delta
    lastTime = millis();

    // 1. Fetch single fresh MPU6050 event & read FSR402
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp); 
    read_fsr();
    
    // 2. Wrap the dynamic variables into a temporary raw local array
    float raw[3] = {a.acceleration.x, a.acceleration.y, a.acceleration.z};
    
    // 3. Populate currentAcc array elements with mg data
    convertToMg(raw, currentAcc);
    
    // 4. Compute Vector Magnitude from current mg properties
    float accMagnitude = calculateAcc(currentAcc);
    
    // 5. Compute true jerk against frozen historical prevAcc registers
    float jerkMagnitude = calculateJerk(currentAcc, prevAcc, dt, axialJerk);
    
    // 6. Stream clean, comma-separated CSV formatting for Edge Impulse ingestion
    Serial.print(currentAcc[0]);   Serial.print(","); // X-axis mg
    Serial.print(currentAcc[1]);   Serial.print(","); // Y-axis mg
    Serial.print(currentAcc[2]);   Serial.print(","); // Z-axis mg
    Serial.print(accMagnitude);    Serial.print(","); // Total Acceleration Magnitude
    Serial.print(jerkMagnitude);   Serial.print(","); // True Resultant Jerk Magnitude
    Serial.print(axialJerk[0]);    Serial.print(","); // X-axis Jerk
    Serial.print(axialJerk[1]);    Serial.print(","); // Y-axis Jerk
    Serial.print(axialJerk[2]);    Serial.print(","); // Z-axis Jerk
    Serial.println(fsrRaw);           // FSR Raw ADC (0 when unpressed)

    // 7. Advance array states to historical registers for the next step iteration
    shift_memory(prevAcc, currentAcc);
  }
}

void setup() {
  Serial.begin(BAUD_RATE);
  while (!Serial) { delay(10); }

  Serial.println("Adafruit MPU6050 + FSR402 Fall Detection Framework");
  Wire.begin(SDA, SCL);

  while (!mpu.begin()) {
    Serial.println("Failed to detect MPU6050 chip over I2C!");
    delay(100);
  }
  Serial.println("MPU6050 Initialised Successfully.");
  
  mpu_settings();
  fsr_init();

  // Priming the historical array data with standard gravity to avoid a fake startup spike
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);
  float raw_start[3] = {a.acceleration.x, a.acceleration.y, a.acceleration.z};
  convertToMg(raw_start, prevAcc);
  
  lastTime = millis();
}

void loop() {
  sensor_loop(); // Runs both MPU6050 and FSR402 synchronously at 50Hz
}