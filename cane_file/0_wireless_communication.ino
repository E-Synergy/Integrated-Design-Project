#include <WiFi.h>
#include <AsyncTCP.h>
#include <ESPAsyncWebServer.h>
#include <WebSerial.h>
#include <ESPmDNS.h>

const char* ssid = "Galaxy S21 Ultra 5G 2c32";
const char* password = "lhxv6723";

volatile bool remoteResetPending = false;

AsyncWebServer server(80);

// Helper macro: prints to BOTH USB Serial and Wireless WebSerial simultaneously
#define LOG_PRINT(...)   do { Serial.print(__VA_ARGS__); WebSerial.print(__VA_ARGS__); } while(0)
#define LOG_PRINTLN(...) do { Serial.println(__VA_ARGS__); WebSerial.println(__VA_ARGS__); } while(0)
#define LOG_PRINTF(...)  do { Serial.printf(__VA_ARGS__); WebSerial.printf(__VA_ARGS__); } while(0)

void recvMsg(uint8_t *data, size_t len) {
    String msg = "";
    for (size_t i = 0; i < len; i++) {
        if (data[i] != '\0') {
            msg += (char)data[i];
        }
    }
    msg.trim();

    if (msg.equalsIgnoreCase("RESET")) {
        remoteResetPending = true;
        WebSerial.println("[CMD] Remote alarm reset requested.");
    } else {
        WebSerial.printf("[CMD] Unknown command: '%s' (Type 'RESET' to clear alarm)\n", msg.c_str());
    }
}

void setup_wireless_comms() {
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password);

    Serial.print("Connecting to Wi-Fi");
    unsigned long wifiStart = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 150000UL) {
        delay(500);
        Serial.print(".");
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\nConnected!");
        Serial.print("Open browser to: http://");
        Serial.print(WiFi.localIP());
        Serial.println("/webserial");

        if (MDNS.begin("fallsensor")) {
            MDNS.addService("http", "tcp", 80);
            Serial.println("Or use: http://fallsensor.local/webserial");
        }
    } else {
        Serial.println("\nWi-Fi timeout. Continuing in offline mode.");
    }

    // Root landing page so visiting http://fallsensor.local/ works directly
    server.on("/", HTTP_GET, [](AsyncWebServerRequest *request) {
        request->send(200, "text/html",
            "<h2>Smart Cane Server Online</h2>"
            "<p><a href='/webserial'>Click here to open WebSerial Monitor</a></p>");
    });

    WebSerial.begin(&server);
    WebSerial.onMessage(recvMsg);
    server.begin();
}