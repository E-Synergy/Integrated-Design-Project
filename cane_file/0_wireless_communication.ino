#include <WiFi.h>
#include <AsyncTCP.h>
#include <ESPAsyncWebServer.h>
#include <WebSerial.h>
#include <WiFiClientSecure.h>
#include <ESPmDNS.h>
#include <UniversalTelegramBot.h>

const char* ssid = "Galaxy S21 Ultra 5G 2c32";
const char* password = "lhxv6723";

volatile bool remoteResetPending = false;
volatile bool alarmActive = false;

const String FIREBASE_HOST = "https://project-name-62403-default-rtdb.asia-southeast1.firebasedatabase.app";
const String BUCKET = "/Gps_tracker";

#define BOT_TOKEN "9043927886:AAFHXr3Fd8uL4-9JgcHYj6IcmWENev9soUo"
const String ALLOWED_CHAT_IDS[] = {"9168491392"};
const int NUM_ALLOWED_USERS = sizeof(ALLOWED_CHAT_IDS) / sizeof(ALLOWED_CHAT_IDS[0]);

WiFiClientSecure telegramClient;
UniversalTelegramBot bot(BOT_TOKEN, telegramClient);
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
    }

    if (msg.equalsIgnoreCase("GPS")) {
        triggerPhoneGPS();
        WebSerial.println("[CMD] GPS sending requested.");
    }

    
}

// Background task pinned to Core 0
void telegramTask(void* pvParameters) {
  for (;;) { // FreeRTOS tasks run in an infinite loop
    int numNewMessages = bot.getUpdates(bot.last_message_received + 1);
    while (numNewMessages) {
      handleNewMessages(numNewMessages);
      numNewMessages = bot.getUpdates(bot.last_message_received + 1);
    }

    // Yield Core 0 for 2000ms so Wi-Fi/TCP background tasks run cleanly (replaces millis() check)
    vTaskDelay(pdMS_TO_TICKS(2000));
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

        telegramClient.setInsecure();
        bot.getUpdates(bot.last_message_received + 1);

        // Spawn the background task on Core 0 with an 8KB stack (TLS requires ~6-8KB)
        xTaskCreatePinnedToCore(
            telegramTask,   // Task function
            "TelegramTask", // Debug name
            8192,           // Stack size in bytes (do not drop below 8192 for HTTPS/TLS)
            NULL,           // Task parameters
            1,              // Priority (1 = standard low priority, won't starve Wi-Fi driver)
            NULL,           // Task handle
            0               // Pin to Core 0 (leaves Core 1 completely free for loop())
        );

                // Root landing page so visiting http://fallsensor.local/ works directly
        server.on("/", HTTP_GET, [](AsyncWebServerRequest *request) {
            request->send(200, "text/html",
                "<h2>Smart Cane Server Online</h2>"
                "<p><a href='/webserial'>Click here to open WebSerial Monitor</a></p>");
        });

        WebSerial.begin(&server);
        WebSerial.onMessage(recvMsg);
        server.begin();

    } else {
        Serial.println("\nWi-Fi timeout. Continuing in offline mode.");
    }
}