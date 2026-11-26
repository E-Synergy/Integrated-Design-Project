#include <WiFi.h>
#include <AsyncTCP.h>
#include <ESPAsyncWebServer.h>
#include <WebSerial.h>
#include <ESPmDNS.h>

const char* ssid = "Galaxy S21 Ultra 5G 2c32";
const char* password = "lhxv6723";

AsyncWebServer server(80);

// Helper macro: prints to BOTH USB Serial and Wireless WebSerial simultaneously
#define LOG_PRINT(...)   do { Serial.print(__VA_ARGS__); WebSerial.print(__VA_ARGS__); } while(0)
#define LOG_PRINTLN(...) do { Serial.println(__VA_ARGS__); WebSerial.println(__VA_ARGS__); } while(0)
#define LOG_PRINTF(...)  do { Serial.printf(__VA_ARGS__); WebSerial.printf(__VA_ARGS__); } while(0)

void setup_wireless_comms() {
    WiFi.mode(WIFI_STA); // Station mode only (saves power, cleaner mDNS)
    WiFi.begin(ssid, password);
    
    Serial.print("Connecting to Wi-Fi");
    unsigned long wifiStart = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 15000UL) {
        delay(500);
        Serial.print(".");
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("\nIP Address: ");
        Serial.println(WiFi.localIP());

        if (MDNS.begin("smartcane")) {
            Serial.println("mDNS responder started: http://smartcane.local/webserial");
        }
    } else {
        Serial.println("\nWi-Fi timeout. Continuing in offline mode.");
    }

    WebSerial.begin(&server);
    server.begin();
}