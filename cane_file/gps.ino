#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>

const String FIREBASE_HOST = "https://project-name-62403-default-rtdb.asia-southeast1.firebasedatabase.app";
const String BUCKET = "/gps_tracker";

bool triggerPhoneGPS() {
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;

  String url = FIREBASE_HOST + BUCKET + "/request_gps.json";
  http.begin(client, url);
  http.addHeader("Content-Type", "application/json");

  int httpCode = http.PUT("1");
  http.end();

  LOG_PRINTLN("Triggered request_gps = 1 | HTTP: " + String(httpCode));
  return (httpCode == 200);
}