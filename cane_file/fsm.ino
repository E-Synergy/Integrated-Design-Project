// =====================================================================
// LEAKY BUCKET, FINITE STATE MACHINE & ALARM ACTIONS
// =====================================================================

void triggerAlarmActions() {
    LOG_PRINTLN("\n>>> [ALARM ACTIVE] Emergency Fall Triggered! <<<\n");
    // Place future BLE notification, MQTT payload, or buzzer pin logic here
}

// Integration point for your authenticated MQTT/BLE handler.
bool consumeAuthorizedRemoteReset() {
    // TODO: Connect to your authenticated remote-command handler.
    return false;
}

void handleResetInputs() {
    bool physicalResetPressed = readPhysicalResetButton();
    bool remoteResetRequested = consumeAuthorizedRemoteReset();

    if (currentState == STATE_ALARM &&
        (physicalResetPressed || remoteResetRequested)) {
        resetFromAlarm();
    }
}

void clearFallConfirmation() {
    leakyBucket = 0;
    suspicionStartTime = 0;
    stillnessAccumulatedMs = 0;
    lastStillnessUpdate = 0;
    previousStillConfidence = false;
}

void enterAlarm() {
    currentState = STATE_ALARM;

    if (!alarmActionTriggered) {
        alarmActionTriggered = true;
        triggerAlarmActions();
    }
}

void resetFromAlarm() {
    if (currentState != STATE_ALARM) {
        return;
    }   //defensive programming

    alarmActionTriggered = false;
    clearFallConfirmation();
    currentState = STATE_WALKING_MONITOR;

    LOG_PRINTLN("-----> Alarm reset. Returning to monitoring.");
}

void updateLeakyBucket(const ModelOutput& preds) {
    if (currentState != STATE_WALKING_MONITOR) {
        return;
    }

    if (preds.p_fall > preds.p_normal && preds.p_fall >= FALL_THRESHOLD) {
        leakyBucket += 35;
    } else if (preds.p_normal > 0.50f) {
        leakyBucket -= 25;
    } else if (preds.p_still > STILL_THRESHOLD) {
        leakyBucket -= 10;
    }

    leakyBucket = constrain(leakyBucket, 0, BUCKET_CAPACITY);
}

void printInferenceDiagnostics(const ModelOutput& preds) {
    LOG_PRINTF(
        "[INFERENCE] P[Normal: %.2f | Fall: %.2f | Still: %.2f] "
        "| Bucket: %d/%d | State: %d\n",
        preds.p_normal,
        preds.p_fall,
        preds.p_still,
        leakyBucket,
        BUCKET_CAPACITY,
        currentState
    );
}

void runFallFSM(const ModelOutput& preds) {
    unsigned long fsmNow = millis();

    switch (currentState) {

        // ----------------------------------------------
        // STATE 1: Normal monitoring
        // ----------------------------------------------
        case STATE_WALKING_MONITOR:
            if (leakyBucket >= BUCKET_TRIGGER_THRESHOLD) {
                suspicionStartTime = fsmNow;
                stillnessAccumulatedMs = 0;
                lastStillnessUpdate = 0;
                previousStillConfidence = false;

                currentState = STATE_FALL_SUSPECTED;
                LOG_PRINTLN("-----> Fall suspected. Waiting for stillness.");
            }
            break;

        // ----------------------------------------------
        // STATE 2: Fall suspected, waiting for stillness
        // ----------------------------------------------
        case STATE_FALL_SUSPECTED:
            if (preds.p_normal > NORMAL_THRESHOLD) {
                LOG_PRINTLN("\n-----> Normal activity detected. Cancelling suspicion.");
                clearFallConfirmation();
                currentState = STATE_WALKING_MONITOR;
                break;
            }

            if (fsmNow - suspicionStartTime >= MAX_STILLNESS_WAIT_MS) {
                LOG_PRINTLN("\n-----> Stillness timeout. Returning to monitoring.");
                clearFallConfirmation();
                currentState = STATE_WALKING_MONITOR;
                break;
            }

            if (preds.p_still > STILL_THRESHOLD) {
                stillnessAccumulatedMs = 0;
                lastStillnessUpdate = fsmNow;
                previousStillConfidence = true;

                currentState = STATE_STILLNESS_CONFIRM;
                LOG_PRINTLN("\n-----> Stillness detected. Starting confirmation.");
            }
            break;

        // ----------------------------------------------
        // STATE 3: Confirm sustained stillness
        // ----------------------------------------------
        case STATE_STILLNESS_CONFIRM:
            if (preds.p_normal > NORMAL_THRESHOLD) {
                LOG_PRINTLN("\n-----> Normal activity resumed. Cancelling alarm.");
                clearFallConfirmation();
                currentState = STATE_WALKING_MONITOR;
                break;
            }

            if (fsmNow - suspicionStartTime >= MAX_STILLNESS_WAIT_MS) {
                LOG_PRINTLN("\n-----> Maximum wait exceeded. Returning to monitoring.");
                clearFallConfirmation();
                currentState = STATE_WALKING_MONITOR;
                break;
            }

            if (preds.p_still > STILL_THRESHOLD) {
                if (previousStillConfidence) {
                    stillnessAccumulatedMs += fsmNow - lastStillnessUpdate;
                }

                previousStillConfidence = true;
                lastStillnessUpdate = fsmNow;

                LOG_PRINTF(
                    "[STILLNESS] Confirmed: %lu / %lu ms\n",
                    stillnessAccumulatedMs,
                    STILLNESS_REQUIRED_MS
                );

                if (stillnessAccumulatedMs >= STILLNESS_REQUIRED_MS) {
                    LOG_PRINTLN("\n-----> Sustained stillness confirmed. ALARM!");
                    enterAlarm();
                }
            } else {
                previousStillConfidence = false;
                lastStillnessUpdate = fsmNow;
                LOG_PRINTLN("\n-----> Stillness interrupted. Confirmation paused.");
            }
            break;

        // ----------------------------------------------
        // STATE 4: Alarm latched
        // ----------------------------------------------
        case STATE_ALARM:
            // enterAlarm() triggers alarm actions only once.
            // Wait for physical or authorized remote reset.
            break;
    }
}