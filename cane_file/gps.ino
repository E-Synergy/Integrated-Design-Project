#include <WiFi.h>
#include <HTTPClient.h>

unsigned long lastTelegramPoll = 0;
const unsigned long POLL_INTERVAL = 10000; // Poll Telegram every 10 seconds

bool firebasePut(String path, String jsonValue) {
  WiFiClientSecure fbClient;
  fbClient.setInsecure();
  HTTPClient http;

  String url = FIREBASE_HOST + BUCKET + path + ".json";
  http.begin(fbClient, url);
  http.addHeader("Content-Type", "application/json");

  int httpCode = http.PUT(jsonValue);
  http.end();

  Serial.println("Firebase PUT " + path + " -> HTTP " + String(httpCode));
  LOG_PRINTLN("Firebase PUT " + path + " -> HTTP " + String(httpCode));
  return(httpCode == 200);
}

bool triggerPhoneGPS() {
  return firebasePut("/request_gps_handshake", "1");
}

bool isAuthorizedUser(const String& chat_id) {
  for (int idx = 0; idx < NUM_ALLOWED_USERS; idx++) {
    if (chat_id == ALLOWED_CHAT_IDS[idx]) {
      return true;
    }
  }
  return false;
}


void handleNewMessages(int numNewMessages) {
  for (int i = 0; i < numNewMessages; i++) {
    String chat_id = bot.messages[i].chat_id;

    // Ignore messages from unauthorized Telegram users
    if (!isAuthorizedUser(chat_id)) {
      bot.sendMessage(chat_id, "Unauthorized user.", "");
      continue;
    }

    String text = bot.messages[i].text;
    text.trim();
    text.toLowerCase();

    LOG_PRINTLN("Authorized Telegram command from " + chat_id + ": " + text);

    if (text == "off alarm") {
      digitalWrite(ALARM_PIN, LOW);
      firebasePut("/alarm_state", "0"); // Optional: keep Firebase status synced
      bot.sendMessage(chat_id, "Alarm turned OFF.", "");
    } 
    else if (text == "on alarm") {
      digitalWrite(ALARM_PIN, HIGH);
      firebasePut("/alarm_state", "1");
      bot.sendMessage(chat_id, "Alarm turned ON.", "");
    } 
    else if (text == "gps" || text == "/gps") {
      bot.sendMessage(chat_id, "Requesting GPS from phone...", "");
      triggerPhoneGPS(); // Phone app will post the Google Maps link directly to Telegram
    }
  }
}