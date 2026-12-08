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

void triggerNotificationsfromAlarm() {
    LOG_PRINTLN("\n>>> [ALARM ACTIVE] Emergency Fall Triggered! <<<\n");
    alarmActive = true;
    // Place future BLE notification, MQTT payload, or buzzer pin logic here
}


// Integration point for your authenticated MQTT/BLE handler.
bool consumeAuthorizedRemoteReset() {
  if (remoteResetPending) {
        remoteResetPending = false;
        return true;
    }
    return false;
}

void handleResetInputs() {
    bool physicalResetPressed = readPhysicalResetButton();
    bool remoteResetRequested = consumeAuthorizedRemoteReset();

    if (currentState == STATE_ALARM &&
        (physicalResetPressed || remoteResetRequested)) {
        alarmActive = false;
        alarmActionTriggered = false;
        clearFallConfirmation();
        currentState = STATE_WALKING_MONITOR;

        LOG_PRINTLN("-----> Alarm reset. Returning to monitoring.");
    }
}