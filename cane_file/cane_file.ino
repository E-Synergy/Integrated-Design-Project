#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "model_params_6.h"
#include <math.h>

Adafruit_MPU6050 mpu;

// --- ESP32 - MPU6050 PIN DECLARATION ---
const int I2C_SDA = 1;
const int I2C_SCL = 2;
const int FSR_PIN = 6;
const int ALARM_PIN = 4;

// --- TIMING & BUFFER CONSTANTS ---
const long BAUD_RATE = 115200;
const unsigned long SAMPLE_INTERVAL_MS = 20; // 50 Hz sampling
const int WINDOW_SAMPLES = 40;              // 40 samples = 0.8s context
const int STRIDE_SAMPLES = 10;               // 10 samples = evaluate every 200ms

// --- ROLLING BUFFER STRUCTURE ---
struct IMUSample {
    float ax, ay, az;      // in milli-G (mg)
    float acc_mag;         // in milli-G (mg)
    float jerk_mag;        // in mg/s
    float force;
};

IMUSample ringBuffer[WINDOW_SAMPLES];
int bufferHead = 0;
int totalSamplesCollected = 0;
int strideCounter = 0;

unsigned long lastSampleTime = 0;
float prevAcc_mg[3] = {0.0f, 0.0f, 0.0f};
bool hasPreviousAccSample = false;
const float GRAVITY_MS2 = 9.80665f;

// --- FSM & VOTING DEFINITIONS ---
enum CaneState {
    STATE_WALKING_MONITOR,
    STATE_FALL_SUSPECTED,
    STATE_STILLNESS_CONFIRM,
    STATE_ALARM
};

volatile CaneState currentState = STATE_WALKING_MONITOR;

int leakyBucket = 0;
const int BUCKET_CAPACITY = 100;
const int BUCKET_TRIGGER_THRESHOLD = 70;

// Model confidence thresholds
const float FALL_THRESHOLD = 0.50f;
const float NORMAL_THRESHOLD = 0.65f;
const float STILL_THRESHOLD = 0.65f;

// FSM timing
const unsigned long MAX_STILLNESS_WAIT_MS = 10000UL; // 10 seconds
const unsigned long STILLNESS_REQUIRED_MS = 3000UL;  // Provisional; tune in testing

unsigned long suspicionStartTime = 0;
unsigned long stillnessAccumulatedMs = 0;
unsigned long lastStillnessUpdate = 0;
bool previousStillConfidence = false;

// Alarm and button handling
const int RESET_BUTTON_PIN = 0; // Button between GPIO25 and GND
volatile bool alarmActionTriggered = false;
extern volatile bool alarmActive;

bool lastButtonReading = HIGH;
bool stableButtonState = HIGH;
unsigned long lastButtonChangeTime = 0;
const unsigned long BUTTON_DEBOUNCE_MS = 40UL;

// --- MODEL PREDICTION OUTPUT STRUCT ---
struct ModelOutput {
    float p_normal;
    float p_fall;
    float p_still;
};

// =====================================================================
// SETUP & MAIN LOOP
// =====================================================================
void setup() {
    initHardware();
    setup_wireless_comms();
}

void loop() {
    // 1. Handle alarm reset inputs
    handleResetInputs();
    digitalWrite(ALARM_PIN, alarmActive ? LOW : HIGH);

    // 2. Sample IMU at 50 Hz; exit early until a 10-sample stride completes
    if (!sampleAndBufferIMU()) {
        return;
    }

    // 3. Extract features and run neural network inference (every 200 ms)
    float features[6];
    extractFeatures(features);
    ModelOutput preds = predict_fall(features);

    // 4. Update leaky bucket & print inference diagnostics
    updateLeakyBucket(preds);
    printInferenceDiagnostics(preds);

    // 5. Advance Finite State Machine
    runFallFSM(preds);
}