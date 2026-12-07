// =====================================================================
// 50 HZ SAMPLING, RING BUFFER & FEATURE EXTRACTION
// =====================================================================

// Returns true only when a full 2-second window is ready AND
// a 10-sample (200 ms) stride has completed.
bool sampleAndBufferIMU() {
    unsigned long now = millis();
    if (now - lastSampleTime < SAMPLE_INTERVAL_MS) {
        return false;
    }

    float dt = (float)(now - lastSampleTime) / 1000.0f;
    lastSampleTime = now;

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    // Read analog FSR402 sensor (make sure const int FSR_PIN is defined globally)
    float force_raw = (float)analogRead(FSR_PIN);

    // Convert raw m/s^2 readings to milli-G (mg)
    float ax_mg = (a.acceleration.x / GRAVITY_MS2) * 1000.0f;
    float ay_mg = (a.acceleration.y / GRAVITY_MS2) * 1000.0f;
    float az_mg = (a.acceleration.z / GRAVITY_MS2) * 1000.0f;

    // 3D Acceleration Magnitude in mg
    float acc_mag = sqrtf(ax_mg * ax_mg + ay_mg * ay_mg + az_mg * az_mg);

    // 3D Resultant Jerk in mg/s matching Python data logger
    float jerk_mag = 0.0f;
    if (hasPreviousAccSample && dt > 0.0f) {
        float jx = (ax_mg - prevAcc_mg[0]) / dt;
        float jy = (ay_mg - prevAcc_mg[1]) / dt;
        float jz = (az_mg - prevAcc_mg[2]) / dt;
        jerk_mag = sqrtf(jx * jx + jy * jy + jz * jz);
    } else {
        hasPreviousAccSample = true;
    }

    prevAcc_mg[0] = ax_mg;
    prevAcc_mg[1] = ay_mg;
    prevAcc_mg[2] = az_mg;

    // Push into circular buffer
    ringBuffer[bufferHead].ax = ax_mg;
    ringBuffer[bufferHead].ay = ay_mg;
    ringBuffer[bufferHead].az = az_mg;
    ringBuffer[bufferHead].acc_mag = acc_mag;
    ringBuffer[bufferHead].jerk_mag = jerk_mag;
    ringBuffer[bufferHead].force = force_raw;

    bufferHead = (bufferHead + 1) % WINDOW_SAMPLES;

    // Wait until the first complete 2-second window exists
    if (totalSamplesCollected < WINDOW_SAMPLES) {
        totalSamplesCollected++;

        if (totalSamplesCollected % STRIDE_SAMPLES == 0) {
            LOG_PRINTF(
                "[Buffer Warmup] %d/%d samples cached\n",
                totalSamplesCollected,
                WINDOW_SAMPLES
            );
        }
        return false;
    }

    // Trigger inference once every 10 new samples (200 ms)
    strideCounter++;
    if (strideCounter < STRIDE_SAMPLES) {
        return false;
    }

    strideCounter = 0;
    return true;
}

void extractFeatures(float features_out[8]) {

    int tail_samples = 15;

    float max_acc = -1e9f;
    float min_acc = 1e9f;
    float sum_acc = 0.0f;
    float max_jerk = -1e9f;
    float max_ay = -1e9f;
    float min_ay = 1e9f;
    float max_force = -1e9f;

    for (int i = 0; i < WINDOW_SAMPLES; i++) {
        int idx = (bufferHead + i) % WINDOW_SAMPLES;
        float mag = ringBuffer[idx].acc_mag;
        float jerk = ringBuffer[idx].jerk_mag;
        float ay = ringBuffer[idx].ay;
        float f = ringBuffer[idx].force;

        if (mag > max_acc) max_acc = mag;
        if (mag < min_acc) min_acc = mag;
        sum_acc += mag;

        if (jerk > max_jerk) max_jerk = jerk;
        if (ay > max_ay) max_ay = ay;
        if (ay < min_ay) min_ay = ay;
        if (f > max_force) max_force = f;
    }

    float mean_acc = sum_acc / WINDOW_SAMPLES;
    float var_acc = 0.0f;
    for (int i = 0; i < WINDOW_SAMPLES; i++) {
        int idx = (bufferHead + i) % WINDOW_SAMPLES;
        float diff = ringBuffer[idx].acc_mag - mean_acc;
        var_acc += diff * diff;
    }
    float std_acc = sqrtf(var_acc / (WINDOW_SAMPLES - 1));

    // Tail end 15 samples (~300ms) for stillness_std & tail_mean_force
    float sum_tail = 0.0f;
    float sum_tail_force = 0.0f;
    for (int i = WINDOW_SAMPLES - tail_samples; i < WINDOW_SAMPLES; i++) {
        int idx = (bufferHead + i) % WINDOW_SAMPLES;
        sum_tail += ringBuffer[idx].acc_mag;
        sum_tail_force += ringBuffer[idx].force;
    }
    float mean_tail = sum_tail / tail_samples;
    float var_tail = 0.0f;
    for (int i = WINDOW_SAMPLES - tail_samples; i < WINDOW_SAMPLES; i++) {
        int idx = (bufferHead + i) % WINDOW_SAMPLES;
        float diff = ringBuffer[idx].acc_mag - mean_tail;
        var_tail += diff * diff;
    }
    float stillness_std = sqrtf(var_tail / (tail_samples - 1));
    float max_y_tilt = max_ay - min_ay;

    float tail_mean_force = sum_tail_force / tail_samples;
    float force_drop = max_force - tail_mean_force;

    features_out[0] = max_acc;
    features_out[1] = min_acc;
    features_out[2] = std_acc;
    features_out[3] = max_jerk;
    features_out[4] = stillness_std;
    features_out[5] = max_y_tilt;
    features_out[6] = tail_mean_force;
    features_out[7] = force_drop;

    // LOG_PRINTF(
    //     "EXTRACTED -> max_acc: %.2f, min_acc: %.2f, std_acc: %.2f, jerk: %.2f, still_std: %.2f, y_tilt: %.2f, tail_f: %.2f, f_drop: %.2f\n",
    //     features_out[0], features_out[1], features_out[2], features_out[3],
    //     features_out[4], features_out[5], features_out[6], features_out[7]
    // );
}